"""Reconstruct Train-only input order and audit invalid teacher-box locations.

Written by the review subagent for an explicit root-run audit. Creating this file
does not execute the audit. It runs no training loss/backward/optimizer update.
Historical successful/failed run files and core formula sources are read only.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import math
from pathlib import Path
import random
import sys
import traceback
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

import integration_run as setup  # Routes runtime caches/temp/config into E09.
import numpy as np
import torch
from ultralytics.nn.distill_model import DistillationModel
from ultralytics.utils import YAML

from frkd.contract import verify_library_contract
from frkd.functional import decode_teacher_boxes, foreground_weights, prepare_gt, teacher_classification_scores
from frkd.trainer import FRKDTrainer


def inside_e09(path):
    path = (HERE / path).resolve() if not Path(path).is_absolute() else Path(path).resolve()
    if not path.is_relative_to(HERE):
        raise ValueError("Every audit source/output must stay inside E09")
    return path


def close(actual, expected, label):
    if not math.isfinite(actual) or not math.isfinite(expected):
        raise AssertionError(f"{label}: non-finite value")
    if not math.isclose(actual, expected, rel_tol=3e-6, abs_tol=1e-10):
        raise AssertionError(f"{label}: reconstructed={actual}, recorded={expected}")


def supporting_targets(targets, row, col, stride, image_hw):
    result = []
    for j, g in enumerate(targets):
        iw = max(0., min(g[2], (col+1)*stride) - max(g[0], col*stride))
        ih = max(0., min(g[3], (row+1)*stride) - max(g[1], row*stride))
        coverage = iw*ih/stride**2
        if coverage > 0:
            result.append({"GT_index": j, "pixel_xyxy": g, "coverage_m_j": coverage,
                           "d640": math.sqrt((g[2]-g[0])*(g[3]-g[1]))*640/max(image_hw)})
    return result


def audit(source_run, output):
    source_run, output = inside_e09(source_run), inside_e09(output)
    if output.exists():
        raise FileExistsError("Use a new output path; never overwrite an audit")
    original = json.loads((source_run / "A3/result.json").read_text())
    if original["status"] != "passed" or original["counters"]["successful_updates"] != 10:
        raise ValueError("Source must be the completed A3 bounded integration")
    rows = [json.loads(line) for line in (source_run / "A3/batches.jsonl").read_text().splitlines()]
    if len(rows) != 128 or [r["micro"] for r in rows] != list(range(128)):
        raise ValueError("This audit requires the complete recorded 128-micro input sequence")
    manifest_path = HERE / "train_subset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    cfg = YAML.load(source_run / "integration_config.yaml")["native_setup"]
    if Path(cfg["data"]).resolve() != (HERE / "dataset.train-only.yaml").resolve():
        raise ValueError("Only the fixed Train64 YAML is allowed")
    if cfg.get("multi_scale") != 0 or cfg.get("workers") != 0:
        raise ValueError("Unexpected data/RNG configuration")
    if not torch.cuda.is_available():
        raise RuntimeError("This audit requires the same CUDA FP16 backend; no fallback")
    torch.set_num_threads(4)
    verify_library_contract()
    stamp = datetime.now(timezone.utc).strftime("location_audit_%Y%m%dT%H%M%SZ")
    directory = Path(__file__).resolve().parent / stamp
    directory.mkdir(parents=True, exist_ok=False)
    cfg.update(project=str(directory), name="setup", exist_ok=False, val=False, plots=False,
               save=False, workers=0, cache=False)
    amp_record = {}
    with patch("ultralytics.engine.trainer.check_amp", side_effect=setup.local_amp_checker(
            amp_record, manifest, directory/"amp_preflight.json")), \
            patch("ultralytics.data.utils.check_font", return_value=None):
        trainer = FRKDTrainer(overrides=cfg, variant="A3")
        trainer._setup_train()
    trainer._model_train()
    model, teacher = trainer.model, trainer.model.teacher_model
    initialization = {"student": setup.state_hash(model.student_model),
                      "projector": setup.state_hash(model.projector), "teacher": setup.state_hash(teacher)}
    if initialization != original["initial"]:
        raise AssertionError("The audit initialization differs from the completed run")
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):
        raise AssertionError("Teacher must remain eval and frozen")
    if (len(trainer.train_loader.dataset) != 64 or len(trainer.test_loader.dataset) != 64
            or set(trainer.train_loader.dataset.im_files) != set(trainer.test_loader.dataset.im_files)
            or trainer.data.get("test")):
        raise AssertionError("Only Train64 may be constructed")
    if not all(Path(p).resolve().is_relative_to(HERE/"integration_data")
               for p in trainer.train_loader.dataset.im_files):
        raise AssertionError("Unexpected data path")
    iterator = iter(trainer.train_loader)
    torch.manual_seed(42); torch.cuda.manual_seed_all(42); random.seed(42); np.random.seed(42)
    teacher_before = setup.state_hash(teacher)
    state = {"status": "running", "scope": "teacher-only geometry-location audit; no optimization or metrics",
             "source_run": str(source_run.relative_to(HERE)),
             "source_result_sha256": setup.sha(source_run/"A3/result.json"),
             "source_batches_sha256": setup.sha(source_run/"A3/batches.jsonl"),
             "manifest_sha256": setup.sha(manifest_path), "initialization": initialization,
             "setup_amp_preflight": amp_record, "matched_input_micros": 0,
             "teacher_only_forward_calls": 0, "training_loss_calls": 0, "backward_calls": 0,
             "optimizer_step_calls": 0, "formal_training_started": False, "val_test_metrics_run": False,
             "locations": [], "batch_summaries": [],
             "source_script_sha256": setup.sha(Path(__file__)),
             "authorship": "Review subagent authored code; explicit --run executes it; independent checks use completed A3 records"}

    def prohibited(*args, **kwargs):
        raise RuntimeError("Training loss/backward/optimizer step is prohibited in a location audit")

    try:
        with patch.object(trainer.optimizer, "step", side_effect=prohibited) as step_spy, \
                patch.object(torch.Tensor, "backward", side_effect=prohibited) as backward_spy, \
                patch.object(model, "loss", side_effect=prohibited) as loss_spy:
            for micro, recorded in enumerate(rows):
                try:
                    raw = next(iterator)
                except StopIteration:
                    iterator = iter(trainer.train_loader)
                    raw = next(iterator)
                raw_hash = setup.batch_hash(raw)
                input_path = source_run / "A3/inputs" / f"micro_{micro:03d}.json"
                reference = json.loads(input_path.read_text())
                if raw_hash != reference["raw_batch_sha256"] or raw_hash != recorded["batch_sha256"]:
                    raise AssertionError(f"Raw augmentation hash mismatch at micro {micro}")
                rng = setup.rng_get()
                try:
                    batch = trainer.preprocess_batch(raw)
                    normalized_hash = setup.batch_hash_cpu(batch)
                    if normalized_hash != reference["normalized_batch_sha256"]:
                        raise AssertionError(f"Normalized tensor/GT hash mismatch at micro {micro}")
                    state["matched_input_micros"] += 1
                    expected_total = sum(l["batch"]["teacher_geometry"]["invalid_geometry_positions"]
                                         for l in recorded["diagnostics"]["levels"])
                    if expected_total == 0:
                        continue
                    gt = prepare_gt(batch)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                        raw_output = teacher(batch["img"])
                    state["teacher_only_forward_calls"] += 1
                    many = DistillationModel.decouple_outputs(None, raw_output, branch="one2many")
                    one = DistillationModel.decouple_outputs(None, raw_output, branch="one2one")
                    head = teacher.model[-1]
                    decoded = decode_teacher_boxes(many, head)
                    scores = teacher_classification_scores(many, one)
                    sizes = [tuple(f.shape[-2:]) for f in many["feats"]]
                    lengths = [h*w for h,w in sizes]
                    batch_locations, summaries = [], []
                    for i,(pred,a,distances,hw) in enumerate(zip(decoded.split(lengths,1), scores.split(lengths,1),
                            many["boxes"].detach().float().split(lengths,2), sizes)):
                        stride = float(head.stride[i])
                        m,q,geometry = foreground_weights(gt,hw,stride,pred,return_stats=True)
                        invalid = geometry["invalid_geometry_mask"]
                        supported = m > 0
                        target = recorded["diagnostics"]["levels"][i]["batch"]
                        geo_target = target["teacher_geometry"]
                        total, inside = int(invalid.sum()), int((invalid & supported).sum())
                        if total != geo_target["invalid_geometry_positions"] or inside != geo_target["invalid_geometry_supported_positions"]:
                            raise AssertionError(f"Geometry counts changed at micro {micro}, P{i+3}")
                        mass = float((m*a)[invalid].sum())
                        close(mass, geo_target["invalid_geometry_supported_Ma_mass"], "invalid Ma mass")
                        close(float((m*a).sum()), target["Z"], "Z")
                        close(float((m*a*q).sum()), target["Q"], "Q")
                        close(float(m[invalid].sum()), geo_target["invalid_geometry_supported_Msum"], "invalid M sum")
                        if total:
                            close(float(a[invalid].mean()), geo_target["classification_response_invalid"]["mean"], "invalid a mean")
                        summaries.append({"level": i+3, "invalid_positions": total,
                                          "invalid_supported_positions": inside, "invalid_supported_Ma_mass": mass,
                                          "recorded_counts_and_quality_mass_match": True})
                        for b,p in torch.nonzero(invalid, as_tuple=False).cpu().tolist():
                            row,col = divmod(p,hw[1])
                            targets = supporting_targets(gt[b].detach().cpu().tolist(), row,col,stride,batch["img"].shape[-2:])
                            M,quality,response = float(m[b,p]),float(q[b,p]),float(a[b,p])
                            if bool(targets) != (M > 0) or quality != 0:
                                raise AssertionError("Invalid geometry support/q contract mismatch")
                            close(M,max((t["coverage_m_j"] for t in targets),default=0.),"independent max coverage")
                            batch_locations.append({"micro":micro,"image_index":b,
                                "batch_image_path":str(Path(batch["im_file"][b]).relative_to(HERE)),
                                "level":i+3,"position":p,"grid_row":row,"grid_col":col,"stride":stride,
                                "anchor_pixels":[(col+.5)*stride,(row+.5)*stride],
                                "regression_branch":"one2many","classification":"dual raw-logit mean then sigmoid",
                                "raw_ltrb":distances[b,:,p].cpu().tolist(),
                                "unmodified_pixel_xyxy":pred[b,p].cpu().tolist(),
                                "classification_response_a":response,"GT_support_M":M,"quality_q":quality,
                                "Ma":M*response,"supporting_augmented_GT":targets})
                    if len(batch_locations) != expected_total:
                        raise AssertionError("Not every recorded invalid location was recovered")
                    state["locations"].extend(batch_locations)
                    state["batch_summaries"].append({"micro":micro,"raw_batch_sha256":raw_hash,
                        "normalized_batch_sha256":normalized_hash,"levels":summaries})
                    setup.dump(directory/f"micro_{micro:03d}_locations.json",state["batch_summaries"][-1] | {"locations":batch_locations})
                    del raw_output,many,one,decoded,scores,batch_locations
                finally:
                    setup.rng_set(rng)
                    model._teacher_feats.clear();model._student_feats.clear()
                setup.dump(output,state)
            state.update(optimizer_step_calls=step_spy.call_count,backward_calls=backward_spy.call_count,
                         training_loss_calls=loss_spy.call_count)
            if step_spy.call_count or backward_spy.call_count or loss_spy.call_count:
                raise AssertionError("Forbidden optimization/training call occurred")
        expected_supported = sum(l["batch"]["teacher_geometry"]["invalid_geometry_supported_positions"]
                                 for r in rows for l in r["diagnostics"]["levels"])
        actual_supported = sum(x["GT_support_M"]>0 for x in state["locations"])
        if state["matched_input_micros"] != 128 or actual_supported != expected_supported:
            raise AssertionError("Incomplete input sequence or supported invalid location total")
        state.update(status="passed",all_128_input_hashes_match=True,
                     teacher_state_unchanged=setup.state_hash(teacher)==teacher_before,
                     student_and_projector_unchanged=(setup.state_hash(model.student_model)==initialization["student"]
                         and setup.state_hash(model.projector)==initialization["projector"]),
                     invalid_location_count=len(state["locations"]),invalid_supported_location_count=actual_supported,
                     invalid_locations_by_level=dict(Counter(str(x["level"]) for x in state["locations"])),
                     audit_directory=str(directory.relative_to(HERE)))
        if not state["teacher_state_unchanged"] or not state["student_and_projector_unchanged"]:
            raise AssertionError("Audit changed model parameters or BN buffers")
        setup.dump(output,state)
        print(json.dumps({k:state[k] for k in ("status","matched_input_micros","teacher_only_forward_calls",
            "invalid_location_count","invalid_supported_location_count","optimizer_step_calls","backward_calls")}))
    except Exception:
        state.update(status="failed",traceback=traceback.format_exc())
        setup.dump(output,state)
        raise
    finally:
        model._teacher_feats.clear();model._student_feats.clear()
        for loader in (trainer.train_loader,trainer.test_loader):
            if hasattr(loader,"close"):loader.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true",required=True)
    parser.add_argument("--source-run",type=Path,default=Path("runs/geometry_retest_20261027T093447Z"))
    parser.add_argument("--output",type=Path,default=Path("geometry_location_audit.json"))
    args=parser.parse_args()
    with (HERE/".integration.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        audit(args.source_run,args.output)


if __name__ == "__main__":
    main()
