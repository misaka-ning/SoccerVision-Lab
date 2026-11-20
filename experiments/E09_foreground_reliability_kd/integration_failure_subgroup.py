"""CPU-only size/presence postprocessing of an archived failure reconstruction.

No model is loaded, no teacher forward is repeated, and no training loss runs.
Only the named E09 reconstruction .pt/.json files are read. This is analytical
foreground quality, not a continuation around the strict decoder failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/failure_diagnostics_20261027T081514Z"))
    args = parser.parse_args()
    runtime = Path(__file__).resolve().parent / "integration_runtime"
    for name in ("tmp", "matplotlib", "ultralytics"):
        (runtime / name).mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(runtime / "tmp"), MPLCONFIGDIR=str(runtime / "matplotlib"),
                      YOLO_CONFIG_DIR=str(runtime / "ultralytics"), PYTHONDONTWRITEBYTECODE="1")
    import torch
    from integration_diagnostics import summary

    here = Path(__file__).resolve().parent
    directory = (here / args.run_dir).resolve()
    if not directory.is_relative_to(here):
        raise ValueError("The archived inputs and subgroup output must remain inside E09")
    tensor_path = directory / "reconstructed_batch.pt"
    json_path = directory / "failure_diagnostics.json"
    original = json.loads(json_path.read_text())
    torch.set_num_threads(4)
    archive = torch.load(tensor_path, map_location="cpu", weights_only=False)
    if archive["kind"] != "Train_only_reconstructed_augmented_batch_not_model_weights":
        raise ValueError("Unexpected archive kind; ordinary weights/datasets are not accepted")
    gt = tuple(target.detach().float().cpu() for target in archive["pixel_gt"])
    if sum(map(len, gt)) != 18 or original["input"]["gt_count"] != 18:
        raise ValueError("This report must describe exactly the archived 18 augmented GT boxes")
    h, w = archive["normalized_batch"]["img"].shape[-2:]
    for targets, recorded in zip(gt, original["input"]["gt_pixel_xyxy"]):
        if targets.tolist() != recorded:
            raise ValueError("Archived pixel GT disagrees with the source diagnostic JSON")
        if not bool(torch.isfinite(targets).all()) or bool((targets[:, 2:] <= targets[:, :2]).any()):
            raise ValueError("Every prepared GT must be finite with positive width/height")

    bins = ("lt16", "16to32", "32to96", "ge96")
    def bin_name(value):
        return bins[0] if value < 16 else bins[1] if value < 32 else bins[2] if value < 96 else bins[3]

    def coverage(target, height, width, stride):
        x = torch.arange(width, dtype=torch.float32).repeat(height) * stride
        y = torch.arange(height, dtype=torch.float32).repeat_interleave(width) * stride
        m = ((torch.minimum(x+stride,target[2])-torch.maximum(x,target[0])).clamp_min(0)
             * (torch.minimum(y+stride,target[3])-torch.maximum(y,target[1])).clamp_min(0) / stride**2)
        if not bool(torch.isfinite(m).all()) or not bool((m > 0).any()):
            raise ValueError("Positive GT must have finite, nonzero continuous support")
        return m.clamp(0, 1)

    output = {
        "scope": "CPU postprocessing of one same-config reconstructed Train batch; no training/validation/test metrics",
        "training_loss_executed": False, "strict_decoder_failure_bypassed": False,
        "backward_calls": 0, "optimizer_step_calls": 0, "model_forward_calls": 0,
        "source": {"tensor_archive":tensor_path.name,"tensor_archive_sha256":hashlib.sha256(tensor_path.read_bytes()).hexdigest(),
            "diagnostic_json":json_path.name,"diagnostic_json_sha256":hashlib.sha256(json_path.read_bytes()).hexdigest(),
            "augmented_raw_batch_sha256":original["input"]["augmented_raw_batch_sha256"],
            "original_failed_batch_byte_identity_verified":False},
        "definitions": {
            "q": "Equation (5) global maximum teacher-GT IoU among GTs with positive continuous support at that position; no eps or teacher-box repair",
            "per_gt_q": "global q restricted to this augmented GT's M_j>0 positions; overlapping GT may participate in global q as equation (5) permits",
            "M_j_weighted_q": "sum(M_j*q_global)/sum(M_j), coverage-only weighting; NOT Ma weighting, NOT rho",
            "d640": "sqrt(augmented pixel width*height)*640/max(current H,current W)",
            "object_summary": "ordinary summary over per-GT q means or per-GT coverage-weighted q means, giving each GT one observation",
            "position_summary": "pooled q values from each member GT support; repeated image/grid positions are counted repeatedly and are NOT independent samples",
            "presence_rho": "read from existing valid_only_conditional_rho; equals analytical full foreground Ma-weighted rho only after all supported boxes are asserted valid; never an executed training loss",
            "empty_gt": "rho remains null; nulls are excluded from summary, never replaced by zero",
            "scene_tags": "image-level Small/Occluded/Blurred are not read or assigned to individual boxes",
        },
        "image_count":len(gt),"augmented_gt_count":18,"image_hw":[h,w],"modes":{},
    }
    for mode, mode_report in original["modes"].items():
        decoded = archive["unmodified_decoded_xyxy_by_mode"][mode].detach().float().cpu()
        if not bool(torch.isfinite(decoded).all()):
            raise ValueError("This bounded reconstruction requires finite archived boxes")
        levels = mode_report["levels"]
        sizes = [tuple(level["feature_hw"]) for level in levels]
        lengths = [height*width for height,width in sizes]
        if decoded.shape != (len(gt),sum(lengths),4):
            raise ValueError("Archived predictions and current level flatten layout disagree")
        per_level = []
        records = [{"image_index":i,"target_index":j,"pixel_xyxy":target.tolist(),
                    "d640":math.sqrt(float((target[2]-target[0])*(target[3]-target[1])))*640/max(h,w),"levels":[]}
                   for i,targets in enumerate(gt) for j,target in enumerate(targets)]
        for record in records:
            record["size_bin"] = bin_name(record["d640"])
        pooled = {name:{str(level["level"]):[] for level in levels} for name in bins}
        unique_positions = {name:{str(level["level"]):set() for level in levels} for name in bins}
        for li,(boxes,level) in enumerate(zip(decoded.split(lengths,dim=1),levels)):
            height,width = sizes[li]
            stride = float(level["stride"])
            if height*stride!=h or width*stride!=w:
                raise ValueError("Feature plane and augmented image coordinates disagree")
            mask = boxes.new_zeros(boxes.shape[:2]); quality = torch.zeros_like(mask)
            valid = (boxes[...,2:]>=boxes[...,:2]).all(-1)
            individual_masks = {}
            for i,targets in enumerate(gt):
                for j,target in enumerate(targets):
                    m = coverage(target,height,width,stride)
                    individual_masks[i,j] = m
                    selected = m > 0
                    if not bool(valid[i,selected].all()):
                        raise ValueError("Invalid teacher box inside a GT support: analytical global q is undefined; stop")
                    pred = boxes[i,selected]
                    intersection = (torch.minimum(pred[:,2:],target[2:])-torch.maximum(pred[:,:2],target[:2])).clamp_min(0).prod(-1)
                    union = (pred[:,2:]-pred[:,:2]).prod(-1)+(target[2:]-target[:2]).prod()-intersection
                    if not bool(torch.isfinite(union).all()) or bool((union<=0).any()):
                        raise ValueError("Invalid IoU union")
                    iou = intersection/union
                    if not bool(torch.isfinite(iou).all()):
                        raise ValueError("Non-finite IoU")
                    mask[i] = torch.maximum(mask[i],m)
                    quality[i,selected] = torch.maximum(quality[i,selected],iou.clamp(0,1))
            saved_m = archive["M_by_mode"][mode][li].float()
            if not torch.allclose(mask,saved_m,rtol=0,atol=1e-7):
                raise ValueError("Recomputed max-envelope M does not match the archived mask")
            if bool(((mask>0)&~valid).any()):
                raise ValueError("Not all GT-supported predictions are valid")
            for record in records:
                i,j = record["image_index"],record["target_index"]
                m = individual_masks[i,j]; selected = m>0
                q = quality[i,selected]
                weighted = float((m*quality[i]).sum()/m.sum())
                record["levels"].append({"level":level["level"],"M_j_sum":float(m.sum()),
                    "supported_positions":int(selected.sum()),"global_q_on_this_GT_support":summary(q),
                    "M_j_weighted_q_not_Ma_rho":weighted})
                name,key = record["size_bin"],str(level["level"])
                pooled[name][key].append(q)
                unique_positions[name][key].update((i,int(p)) for p in torch.where(selected)[0])
            per_level.append({"level":level["level"],"all_GT_supported_boxes_valid":True,
                "invalid_outside_GT_support":int(((mask==0)&~valid).sum()),
                "unique_global_supported_q":summary(quality[mask>0])})
        groups = {}
        for name in bins:
            members = [record for record in records if record["size_bin"]==name]
            grouped_levels = []
            for li,level in enumerate(levels):
                key = str(level["level"])
                q_values = torch.cat(pooled[name][key]) if pooled[name][key] else torch.empty(0)
                object_stats = [record["levels"][li] for record in members]
                grouped_levels.append({"level":level["level"],
                    "per_object_q_mean":summary(row["global_q_on_this_GT_support"]["mean"] for row in object_stats),
                    "per_object_M_j_weighted_q_not_Ma_rho":summary(row["M_j_weighted_q_not_Ma_rho"] for row in object_stats),
                    "pooled_support_position_q_with_duplicates":summary(q_values),
                    "unique_image_grid_positions":len(unique_positions[name][key]),
                    "duplicate_position_observations":q_values.numel()-len(unique_positions[name][key])})
            groups[name] = {"gt_count":len(members),"d640":summary(record["d640"] for record in members),"levels":grouped_levels}
        overall=[]
        for li,level in enumerate(levels):
            key=str(level["level"])
            chunks=[chunk for name in bins for chunk in pooled[name][key]]
            all_positions=torch.cat(chunks) if chunks else torch.empty(0)
            unique=set().union(*(unique_positions[name][key] for name in bins))
            overall.append({"level":level["level"],
                "per_object_q_mean":summary(record["levels"][li]["global_q_on_this_GT_support"]["mean"] for record in records),
                "per_object_M_j_weighted_q_not_Ma_rho":summary(record["levels"][li]["M_j_weighted_q_not_Ma_rho"] for record in records),
                "pooled_support_position_q_with_duplicates":summary(all_positions),
                "unique_image_grid_positions":len(unique),"duplicate_position_observations":all_positions.numel()-len(unique)})
        presence = {}
        for level in levels:
            rows = level["images"]
            for row in rows:
                if row["invalid_GT_supported_positions"]!=0:
                    raise ValueError("Source report contradicts all-valid supported geometry")
                if row["gt_count"]==0 and row["valid_only_conditional_rho"] is not None:
                    raise ValueError("Empty image rho must stay null")
                if row["gt_count"]>0 and (row["Z"]<=0 or row["valid_only_conditional_rho"] is None):
                    raise ValueError("This archived positive image is expected to have positive foreground mass")
            presence[str(level["level"])]={name:{"image_count":len(selected),
                "rho_per_image":[{"image_index":row["image_index"],"analytical_rho_not_executed_loss":row["valid_only_conditional_rho"]} for row in selected],
                "analytical_rho_summary":summary(row["valid_only_conditional_rho"] for row in selected)}
                for name,selected in (("positive",[row for row in rows if row["gt_count"]>0]),("empty",[row for row in rows if row["gt_count"]==0]))}
        output["modes"][mode]={"validity_checks":per_level,"per_GT_records":records,"size_groups":groups,
            "overall_object_and_support_summaries":overall,"presence_groups":presence}
    output["source_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    target = directory / "subgroup_diagnostics.json"
    target.write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(target),"gt_count":18,"CPU_only":True,"model_forwards":0,"training_loss_executed":False}))


if __name__ == "__main__":
    main()
