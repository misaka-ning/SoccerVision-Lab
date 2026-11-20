"""Explicit, no-optimization reconstruction of the first Train-batch failure.

Run only with --run. Never repairs reversed boxes or calls a training loss.
The original failed batch was not persisted: this is a same-configuration
reconstruction, not a verified byte-identical replay of an archived batch.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    parser.add_argument("--reference-run", default="runs/integration_20261027T075437Z")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    # This import establishes the existing E09-only cache/temp/config paths.
    import integration_run as setup
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from ultralytics.nn.distill_model import DistillationModel
    from ultralytics.utils import YAML
    from ultralytics.utils.tal import dist2bbox, make_anchors
    from frkd.functional import prepare_gt, decode_teacher_boxes, teacher_classification_scores
    from frkd.trainer import FRKDTrainer
    from integration_diagnostics import summary, _size_bin

    here = Path(__file__).resolve().parent
    reference = (here / args.reference_run).resolve()
    output = (args.output or here / "runs" / datetime.now(timezone.utc).strftime("failure_diagnostics_%Y%m%dT%H%M%SZ")).resolve()
    if not output.is_relative_to(here) or not reference.is_relative_to(here):
        raise ValueError("reference and all outputs must remain inside E09")
    output.mkdir(parents=True, exist_ok=False)
    setup.verify_library_contract()
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("This explicit reconstruction requires CUDA; no training is started")
    config_file = here / "integration_config.yaml"
    config = YAML.load(config_file)["native_setup"]
    config.update(project=str(output), name="native_setup", exist_ok=False)
    manifest_file = here / "train_subset_manifest.json"
    manifest = json.loads(manifest_file.read_text())
    if manifest["source_usage"] != "train" or len(manifest["entries"]) != 64:
        raise ValueError("Only the existing isolated 64-image Train subset is permitted")
    assert setup.sha(config["model"]) == "c3da7bd3f2ef6107640c36e8fb34dcef304b195f3115b958612cef711e062710"
    assert setup.sha(config["distill_model"]) == "285c198aff043fe7e7486515dbdc1a2cc02db5daf9a0f55f8ce3c6cabf2743ac"
    # Native setup constructs optimizer/EMA; no update, student loss or backward
    # is called. The already completed local AMP preflight is not repeated on
    # student images: this diagnostic compares the teacher itself below.
    with patch("ultralytics.engine.trainer.check_amp", return_value=True), patch("ultralytics.data.utils.check_font", return_value=None):
        trainer = FRKDTrainer(overrides=config, variant="A2")
        trainer._setup_train()
    model = trainer.model
    trainer.epoch = 0
    trainer._model_train()
    initial = {"student": setup.state_hash(model.student_model), "projector": setup.state_hash(model.projector), "teacher": setup.state_hash(model.teacher_model)}
    expected_initial = json.loads((reference / "A2" / "initialization.json").read_text())
    if initial != expected_initial:
        raise RuntimeError("Reconstructed initialization differs from the referenced failed run")
    isolated_paths = {str((here / item["isolated_image_relative"]).resolve()) for item in manifest["entries"]}
    if {str(Path(path).resolve()) for path in trainer.train_loader.dataset.im_files} != isolated_paths:
        raise RuntimeError("Native loader did not use exactly the isolated 64 Train images")
    iterator = iter(trainer.train_loader)
    # Preserve the ordering in integration_run.run_variant: iterator first,
    # then seed global augmentation RNG, then request its first microbatch.
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    random.seed(42)
    np.random.seed(42)
    raw_batch = next(iterator)
    fingerprint = setup.batch_hash(raw_batch)
    batch = trainer.preprocess_batch(raw_batch)
    gt = prepare_gt(batch)
    teacher = model.teacher_model.eval()
    head = teacher.model[-1]
    if head.reg_max != 1:
        raise ValueError("The diagnostic is specific to the actual reg_max=1 teacher")
    teacher_before = setup.state_hash(teacher)
    image = batch["img"]
    report = {
        "scope": "same-config first augmented Train microbatch reconstruction; failure diagnosis only",
        "reference_run": str(reference.relative_to(here)),
        "reconstruction": {"original_first_batch_hash_was_not_saved": True, "byte_identity_with_original_failure_verified": False,
            "seed": 42, "order": "native setup; train iterator creation; reset torch/CUDA/Python/NumPy seed42; first next(iterator)",
            "setup_amp_preflight": "check_amp returns true only for native setup; diagnostic teacher FP32/AMP forwards are explicitly measured below",
            "amp_admission_rechecked":False,
            "prior_amp_admission_record":str((reference/"A2"/"amp_preflight.json").relative_to(here)),
            "prior_amp_admission_record_sha256":setup.sha(reference/"A2"/"amp_preflight.json"),
            "native_constructor_probe":"DistillationModel native construction includes student/teacher shape-probe forwards; only post-setup diagnostic forwards are teacher-only",
            "initialization_matches_reference": True, "initialization": initial},
        "input": {"augmented_raw_batch_sha256": fingerprint, "img_shape": list(image.shape),
            "normalized_img_tensor_sha256": setup.batch_hash({key: value.detach().cpu() for key, value in batch.items() if key in ("img", "bboxes", "batch_idx", "cls")}),
            "isolated_batch_im_files": [str(path) for path in raw_batch.get("im_file", [])],
            "gt_pixel_xyxy": [target.cpu().tolist() for target in gt], "gt_count": sum(map(len, gt)),
            "gt_objects": [{"image_index":i,"target_index":j,
                "d640":float((target[2:]-target[:2]).prod().sqrt())*640/max(image.shape[-2:]),
                "size_bin":_size_bin(float((target[2:]-target[:2]).prod().sqrt())*640/max(image.shape[-2:])),
                "scope":"size of current augmented box; no image-level scene tag inherited"}
                for i,targets in enumerate(gt) for j,target in enumerate(targets)],
            "manifest_sha256": setup.sha(manifest_file), "config_sha256": setup.sha(config_file)},
        "no_optimization": {"training_loss_calls": 0, "backward_calls": 0, "optimizer_step_calls": 0,
            "optimizer_constructed_by_native_setup": True, "formal_training_started": False, "val_test_metrics_run": False},
        "box_policy": "Original raw distances and decoded coordinates are never clipped, sorted, swapped, repaired, NMS-filtered or fed to a permissive training loss.",
        "modes": {},
    }

    def masks_and_known_quality(decoded, sizes, strides):
        masks, qualities, validities = [], [], []
        for boxes, (height, width), stride in zip(decoded.split([h*w for h,w in sizes], 1), sizes, strides):
            valid = (boxes[..., 2:] >= boxes[..., :2]).all(-1) & torch.isfinite(boxes).all(-1)
            m, q = boxes.new_zeros(boxes.shape[:2]), boxes.new_zeros(boxes.shape[:2])
            x = torch.arange(width, device=boxes.device, dtype=torch.float32).repeat(height) * stride
            y = torch.arange(height, device=boxes.device, dtype=torch.float32).repeat_interleave(width) * stride
            for b, targets in enumerate(gt):
                for target in targets:
                    coverage = ((torch.minimum(x+stride,target[2])-torch.maximum(x,target[0])).clamp_min(0)
                                * (torch.minimum(y+stride,target[3])-torch.maximum(y,target[1])).clamp_min(0) / stride**2)
                    m[b] = torch.maximum(m[b], coverage)
                    selected = (coverage > 0) & valid[b]
                    pred = boxes[b, selected]
                    if pred.numel():
                        intersection = (torch.minimum(pred[:,2:],target[2:])-torch.maximum(pred[:,:2],target[:2])).clamp_min(0).prod(-1)
                        area = (pred[:,2:]-pred[:,:2]).prod(-1)
                        target_area = (target[2:]-target[:2]).prod()
                        q[b,selected] = torch.maximum(q[b,selected], intersection/(area+target_area-intersection))
            masks.append(m); qualities.append(q); validities.append(valid)
        return masks, qualities, validities

    def selection_stats(a, distances, boxes, m, q_known, valid, stride, hw):
        support = m > 0
        invalid = ~valid
        base = m*a
        z = float(base.sum())
        invalid_mass = float(base[invalid].sum())
        known_q_mass = float((base*valid*q_known).sum())
        valid_mass = float(base[valid].sum())
        invalid_supported = invalid & support
        candidates = torch.where(invalid_supported)[0].tolist()[:4]
        candidates += [p for p in torch.where(invalid & ~support)[0].tolist()[:2] if p not in candidates]
        examples = []
        for p in candidates:
            raw = distances[:,p]
            box = boxes[p]
            examples.append({"position":p,"grid_xy":[p%hw[1],p//hw[1]],
                "anchor_center_pixels":[(p%hw[1]+.5)*stride,(p//hw[1]+.5)*stride],
                "raw_ltrb":raw.cpu().tolist(),"raw_l_plus_r":float(raw[0]+raw[2]),"raw_t_plus_b":float(raw[1]+raw[3]),
                "unmodified_pixel_xyxy":box.cpu().tolist(),"decoded_width_height":(box[2:]-box[:2]).cpu().tolist(),
                "classification_response_a":float(a[p]),"GT_cell_coverage_M":float(m[p]),"GT_supported":bool(support[p])})
        return {"positions":a.numel(),"reversed_or_nonfinite_boxes":int(invalid.sum()),
            "reversed_x_count":int((boxes[:,2]<boxes[:,0]).sum()),"reversed_y_count":int((boxes[:,3]<boxes[:,1]).sum()),
            "zero_area_ordered_boxes":int((valid & ((boxes[:,2]==boxes[:,0]) | (boxes[:,3]==boxes[:,1]))).sum()),
            "negative_raw_distance_entries":int((distances<0).sum()),
            "GT_supported_positions":int(support.sum()),"invalid_GT_supported_positions":int(invalid_supported.sum()),
            "Msum":float(m.sum()),"Z":z,"invalid_supported_Ma_mass":invalid_mass,
            "known_valid_Q":known_q_mass,"valid_Ma_mass":valid_mass,
            "invalid_scores":summary(a[invalid]),"invalid_supported_scores":summary(a[invalid_supported]),
            "valid_supported_q":summary(q_known[valid & support]),
            "valid_only_conditional_rho":known_q_mass/valid_mass if valid_mass>0 else None,
            "hypothetical_full_rho_if_all_supported_boxes_valid":known_q_mass/z if z>0 and not bool(invalid_supported.any()) else None,
            "actual_executed_rho":None,
            "actual_rho_reason":"strict decoder blocks every training loss; invalid supported q is undefined",
            "hypothetical_rho_interval_assuming_unknown_q_in_0_1":[known_q_mass/z,(known_q_mass+invalid_mass)/z] if z>0 else None,
            "conditional_statistics_are_not_the_executed_loss":True,"examples":examples}

    saved_masks = {}
    decoded_by_mode = {}
    def prohibited(*unused_args, **unused_kwargs):
        raise RuntimeError("Backward/optimizer execution is prohibited in failure diagnosis")
    with patch.object(trainer.optimizer,"step",side_effect=prohibited) as step_spy, patch.object(torch.Tensor,"backward",side_effect=prohibited) as backward_spy:
        for mode in ("fp32", "amp_fp16"):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize(); start = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda",dtype=torch.float16,enabled=mode=="amp_fp16"):
                teacher_output = teacher(image)
            torch.cuda.synchronize(); forward_ms = (time.perf_counter()-start)*1000
            many = DistillationModel.decouple_outputs(None,teacher_output,branch="one2many")
            one = DistillationModel.decouple_outputs(None,teacher_output,branch="one2one")
            sizes = [tuple(f.shape[-2:]) for f in many["feats"]]
            strides = [float(s) for s in head.stride]
            assert all(h*s==image.shape[-2] and w*s==image.shape[-1] for (h,w),s in zip(sizes,strides))
            start = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda",enabled=False):
                layout = [torch.empty((f.shape[0],0,*f.shape[-2:]),device=image.device,dtype=torch.float32) for f in many["feats"]]
                anchors, position_strides = make_anchors(layout,head.stride.float(),.5)
                decoded = dist2bbox(many["boxes"].detach().float().permute(0,2,1),anchors,xywh=False,dim=-1)*position_strides
                scores = teacher_classification_scores(many,one)
                # Native API consistency includes its negative-width outputs;
                # convert only the declared xywh representation, never repair.
                native = head._get_decode_boxes(many).float().permute(0,2,1)
                if not head.end2end and not head.xyxy:
                    native = torch.cat((native[...,:2]-native[...,2:]*.5,native[...,:2]+native[...,2:]*.5),-1)
            torch.cuda.synchronize(); decode_ms = (time.perf_counter()-start)*1000
            strict = {"raised":False,"exception":None}
            try:
                decode_teacher_boxes(many,head)
            except Exception as exc:
                strict = {"raised":True,"exception":f"{type(exc).__name__}: {exc}"}
            masks, qualities, validities = masks_and_known_quality(decoded,sizes,strides)
            lengths = [h*w for h,w in sizes]
            levels=[]
            for index,(a,d,b,m,q,v) in enumerate(zip(scores.split(lengths,1),many["boxes"].detach().float().split(lengths,2),decoded.split(lengths,1),masks,qualities,validities)):
                images=[{"image_index":i,"gt_count":len(gt[i]),**selection_stats(a[i],d[i],b[i],m[i],q[i],v[i],strides[index],sizes[index])} for i in range(len(gt))]
                levels.append({"level":index+3,"stride":strides[index],"feature_hw":list(sizes[index]),"images":images,
                    "batch_counts":{key:sum(row[key] for row in images) for key in ("positions","reversed_or_nonfinite_boxes","GT_supported_positions","invalid_GT_supported_positions","negative_raw_distance_entries")},
                    "batch_Z":sum(row["Z"] for row in images),"batch_actual_executed_rho":None,
                    "batch_valid_supported_q":summary(q[v & (m>0)]),
                    "batch_invalid_scores":summary(a[~v]),"batch_invalid_supported_scores":summary(a[(~v)&(m>0)]),
                    "batch_known_valid_Q":sum(row["known_valid_Q"] for row in images),
                    "batch_invalid_supported_Ma_mass":sum(row["invalid_supported_Ma_mass"] for row in images)})
                aggregate=levels[-1]
                aggregate["batch_hypothetical_rho_interval_assuming_unknown_q_in_0_1"]=(
                    [aggregate["batch_known_valid_Q"]/aggregate["batch_Z"],
                     (aggregate["batch_known_valid_Q"]+aggregate["batch_invalid_supported_Ma_mass"])/aggregate["batch_Z"]]
                    if aggregate["batch_Z"]>0 else None)
            comparison = {"max_abs_xyxy_difference":float((decoded-native).abs().max()),
                "allclose_atol_1em3_rtol_1em5":bool(torch.allclose(decoded,native,atol=1e-3,rtol=1e-5)),
                "native_api":"Detect._get_decode_boxes(raw); declared xywh converted algebraically to xyxy",
                "our_api":"official make_anchors(feats,stride,.5), dist2bbox(raw.float().permute,xywh=False), pixel stride multiply"}
            report["modes"][mode]={"teacher_forward_wall_ms":forward_ms,"decode_and_classification_wall_ms":decode_ms,
                "diagnostic_peak_allocated_bytes":torch.cuda.max_memory_allocated(),"diagnostic_peak_reserved_bytes":torch.cuda.max_memory_reserved(),
                "cost_scope":"teacher-only reconstruction diagnostics; not any group training peak or optimizer-step latency",
                "native_decode_consistency":comparison,"strict_decoder":strict,"levels":levels}
            decoded_by_mode[mode]=decoded.cpu()
            saved_masks[mode]=[m.cpu() for m in masks]
            setup.dump(output/"failure_diagnostics.json",report)
            # Draw exact GT and invalid-box endpoint segments. A reversed box is
            # never turned into a visually valid rectangle by sorting endpoints.
            for i in range(min(2,len(gt))):
                rgb=Image.fromarray((image[i].cpu().permute(1,2,0).numpy()*255).round().astype(np.uint8))
                width,height=rgb.size; header=34
                board=Image.new("RGB",(width*2,(height+header)*2),(20,20,20))
                panels=[rgb.copy()]
                for index,m in enumerate(masks):
                    heat=Image.fromarray(m[i].reshape(sizes[index]).cpu().numpy().astype(np.float32),"F").resize((width,height),Image.Resampling.NEAREST)
                    alpha=np.asarray(heat)[...,None]*.8; base=np.asarray(rgb,dtype=np.float32)
                    color=np.zeros_like(base);color[...,0]=255;color[...,1]=160
                    panels.append(Image.fromarray((base*(1-alpha)+color*alpha).round().astype(np.uint8)))
                for p,panel in enumerate(panels):
                    draw=ImageDraw.Draw(panel)
                    for target in gt[i].cpu().tolist(): draw.rectangle(tuple(target),outline=(30,255,60),width=2)
                    if p==0:
                        for level in levels:
                            for example in level["images"][i]["examples"][:2]:
                                x1,y1,x2,y2=example["unmodified_pixel_xyxy"]
                                draw.line((x1,y1,x2,y2),fill=(255,40,80),width=2)
                                draw.ellipse((x1-2,y1-2,x1+2,y1+2),fill=(255,255,255))
                    x,y=(p%2)*width,(p//2)*(height+header)
                    board.paste(panel,(x,y+header))
                    ImageDraw.Draw(board).text((x+4,y+4),f"{mode}: augmented Train, GT green, invalid endpoints red" if p==0 else f"P{p+2} M absolute [0,1]; no target enlargement",fill=(240,240,240))
                board.save(output/f"{mode}_augmented_train_{i:02d}.png")
        report["no_optimization"].update(optimizer_step_calls=step_spy.call_count,backward_calls=backward_spy.call_count)
    torch.save({"kind":"Train_only_reconstructed_augmented_batch_not_model_weights","raw_batch":setup.cpu_tree(raw_batch),
        "normalized_batch":setup.cpu_tree(batch),"pixel_gt":setup.cpu_tree(gt),"M_by_mode":saved_masks,
        "unmodified_decoded_xyxy_by_mode":decoded_by_mode},output/"reconstructed_batch.pt")
    report["teacher_state_unchanged"]=setup.state_hash(teacher)==teacher_before
    report["amp_vs_fp32_decoded_max_abs"] = float((decoded_by_mode["fp32"]-decoded_by_mode["amp_fp16"]).abs().max())
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            with torch.no_grad():
                try: decode_teacher_boxes(many,head)
                except ValueError: pass  # Preserve, rather than bypass, the reproduced failure.
        report["strict_decode_cpu_scalar_profile"]={
            "scope":"one additional strict decode of captured AMP raw output; not full quality/training pipeline",
            "events":[{"name":event.key,"count":event.count,"self_cpu_ms":event.self_cpu_time_total/1000,
                       "cpu_total_ms":event.cpu_time_total/1000}
                      for event in prof.key_averages() if event.key in {"aten::item","aten::_local_scalar_dense"}]}
        prof.export_chrome_trace(str(output/"strict_decode_cpu_profile.json"))
    except Exception as exc:
        report["strict_decode_cpu_scalar_profile"]={"profiling_error":repr(exc)}
    report["artifacts"]={path.name:setup.sha(path) for path in sorted(output.iterdir()) if path.is_file() and path.name!="failure_diagnostics.json"}
    report["source_sha256"] = setup.sha(Path(__file__))
    setup.dump(output/"failure_diagnostics.json",report)
    for loader in (trainer.train_loader,trainer.test_loader):
        if hasattr(loader,"close"):loader.close()
    print(json.dumps({"output":str(output),"teacher_state_unchanged":report["teacher_state_unchanged"],"optimization_calls":report["no_optimization"],
        "strict_failure":{key:value["strict_decoder"] for key,value in report["modes"].items()}},ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
