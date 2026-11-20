"""Bounded Train-only integration: real native setup, never Trainer.train/validate.

Run explicitly with --run. Core FR-KD files and installed libraries stay unchanged.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = HERE / "integration_runtime"
for name in ("tmp", "matplotlib", "ultralytics"):
    (RUNTIME / name).mkdir(parents=True, exist_ok=True)
os.environ.update(TMPDIR=str(RUNTIME / "tmp"), MPLCONFIGDIR=str(RUNTIME / "matplotlib"),
                  YOLO_CONFIG_DIR=str(RUNTIME / "ultralytics"),
                  CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONDONTWRITEBYTECODE="1")
import numpy as np
import torch
from PIL import Image
from ultralytics.data.augment import LetterBox
from ultralytics.utils import YAML
from frkd.contract import verify_library_contract
from frkd.trainer import FRKDTrainer
import frkd.model as model_module
from integration_diagnostics import analyze_teacher_batch, save_diagnostic, summary, SIZE_BINS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def state_hash(model):
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        a = value.detach().cpu().contiguous().numpy()
        h.update(key.encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())
    return h.hexdigest()


def rng_get():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())


def rng_set(value):
    random.setstate(value[0]); np.random.set_state(value[1]); torch.set_rng_state(value[2]); torch.cuda.set_rng_state_all(value[3])


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_tree(v) for v in value)
    return deepcopy(value)


def tensor_norm(grads):
    selected = [g.detach().float() for g in grads if g is not None]
    if not selected:
        return 0.0
    checks = torch.stack([torch.isfinite(g).all() for g in selected])
    if not bool(checks.all()):
        raise FloatingPointError("Non-finite unscaled component gradient")
    return float(torch.stack(torch._foreach_norm(selected)).double().square().sum().sqrt())


def component_norms(grads, parameters, model):
    student = {id(p) for p in model.student_model.parameters()}
    projector = {id(p) for p in model.projector.parameters()}
    return {"total": tensor_norm(grads),
            "student": tensor_norm(g for g, p in zip(grads, parameters) if id(p) in student),
            "projector": tensor_norm(g for g, p in zip(grads, parameters) if id(p) in projector)}


def persist_before_forward(run, micro, raw_batch, batch, raw_fingerprint=None):
    """Durable input evidence exists even if the very next forward raises."""
    tensors = {key: batch[key].detach().cpu().contiguous() for key in ("img", "bboxes", "batch_idx", "cls")}
    record = {"micro": micro, "event": "before_forward", "raw_batch_sha256": raw_fingerprint,
              "raw_fingerprint_available": raw_fingerprint is not None,
              "normalized_batch_sha256": batch_hash(tensors),
              "tensor_sha256": {key: hashlib.sha256(value.numpy().tobytes()).hexdigest() for key, value in tensors.items()},
              "shapes": {key: list(value.shape) for key, value in tensors.items()},
              "files": [str(Path(p).relative_to(HERE)) for p in batch["im_file"]],
              "augmented_normalized_xywh": tensors["bboxes"].tolist(),
              "batch_idx": tensors["batch_idx"].tolist(), "cls": tensors["cls"].tolist()}
    dump(run / "inputs" / f"micro_{micro:03d}.json", record)
    if micro == 0:
        torch.save({"kind": "Train_augmented_before_forward_not_checkpoint", **tensors}, run / "first_augmented_batch.pt")
    return record


def batch_hash_cpu(batch):
    return batch_hash({key: batch[key].detach().cpu() for key in ("img", "bboxes", "batch_idx", "cls")})


def scalar_step(optimizer, parameter):
    value = optimizer.state.get(parameter, {}).get("step", 0)
    return float(value) if not torch.is_tensor(value) else float(value.item())


def batch_hash(batch):
    h = hashlib.sha256()
    for key in ("img", "bboxes", "batch_idx", "cls"):
        h.update(key.encode()); h.update(batch[key].contiguous().numpy().tobytes())
    return h.hexdigest()


def local_amp_checker(record, manifest, output):
    def check(model):
        from ultralytics.utils.nms import non_max_suppression
        prior = model.training
        candidates = sorted((e for e in manifest["entries"] if e["box_count"]),
                            key=lambda e: max(o["d640"] for o in e["boxes"]), reverse=True)[:2]
        tensor = []
        for item in candidates:
            with Image.open(HERE/item["isolated_image_relative"]) as im:
                image = np.asarray(im.convert("RGB"))
            image = LetterBox(new_shape=(640, 640))(image=image)
            tensor.append(torch.from_numpy(image.copy()).permute(2, 0, 1))
        x = torch.stack(tensor).to("cuda").float()/255
        before = state_hash(model)
        model.eval()
        modes = [m.end2end for m in (model.student_model, model.teacher_model)]
        record.update(scope="local native-style detection-result AMP check; no GT matching or evaluation",
                      images=[e["isolated_image_relative"] for e in candidates], input_shape=list(x.shape),
                      atol=.5, rtol=1e-5, confidence=.25, nms_iou=.7, components={})
        try:
            for name, component in (("student",model.student_model),("teacher",model.teacher_model)):
                component.end2end = False
                with torch.no_grad():
                    a = component(x)[0].float()
                    with torch.autocast("cuda",dtype=torch.float16): b = component(x)[0].float()
                assert bool(torch.isfinite(a).all() and torch.isfinite(b).all())
                aa=non_max_suppression(a.clone(),conf_thres=.25,iou_thres=.7,nc=1)
                bb=non_max_suppression(b.clone(),conf_thres=.25,iou_thres=.7,nc=1)
                shape_match=all(u.shape==v.shape for u,v in zip(aa,bb))
                passed=shape_match and all(torch.allclose(u,v,atol=.5,rtol=1e-5) for u,v in zip(aa,bb))
                record["components"][name]={"passed":passed,"fp32_counts":[len(u) for u in aa],
                    "amp_counts":[len(v) for v in bb],"raw_coordinate_max_abs":float((a[:,:4]-b[:,:4]).abs().max()),
                    "detection_max_abs":max((float((u-v).abs().max()) for u,v in zip(aa,bb) if u.numel()),default=None) if shape_match else None}
                dump(output,record)
                if not passed: raise RuntimeError("Local native-style AMP detection check failed")
            assert sum(record["components"]["teacher"]["fp32_counts"])>0,"Teacher AMP check has no detections"
            record["passed"]=True
        finally:
            for component,mode in zip((model.student_model,model.teacher_model),modes):component.end2end=mode
            model.train(prior);model._teacher_feats.clear();model._student_feats.clear()
            record["model_state_unchanged"]=state_hash(model)==before
            dump(output,record)
        assert record["model_state_unchanged"]
        return True
    return check


def negative_view(manifest, run):
    target = run / "negative_probe_data"
    for part in ("images/train", "labels/train"):
        (target / part).mkdir(parents=True, exist_ok=False)
    for item in manifest["entries"]:
        if item["box_count"]:
            continue
        for kind, part in (("image", "images"), ("label", "labels")):
            source = HERE / item[f"isolated_{kind}_relative"]
            shutil.copy2(source, target / part / "train" / source.name)
    return target / "images/train"


def lifecycle(trainer, batch, negative_images, run, counters):
    model = trainer.model
    model.zero_grad(set_to_none=True)
    # Probe an independent clone: do not change short-run BN state with an extra negative pass.
    probe = deepcopy(model).train()
    loader = trainer.get_dataloader(str(negative_images), batch_size=8, rank=-1, mode="train")
    negative = trainer.preprocess_batch(next(iter(loader)))
    assert negative["bboxes"].numel() == 0
    with torch.autocast("cuda", dtype=torch.float16):
        losses, items = probe(negative)
    losses.sum().backward()
    negative_result = {"images": len(negative["img"]), "gt_count": 0,
                       "kd_loss": float(items["dis_loss"]),
                       "det_loss": float(losses[:-1].sum().detach()) / len(negative["img"]),
                       "student_gradient_norm": tensor_norm(p.grad for p in probe.student_model.parameters()),
                       "projector_gradient_norm": tensor_norm(p.grad for p in probe.projector.parameters()),
                       "foreground_rho": None, "optimizer_updates": 0}
    assert negative_result["kd_loss"] == 0 and negative_result["det_loss"] > 0
    assert negative_result["student_gradient_norm"] > 0 and negative_result["projector_gradient_norm"] == 0
    del probe, losses, items, negative
    if hasattr(loader, "close"): loader.close()

    assert trainer.ema.ema.teacher_model is None
    with torch.no_grad():
        validation_loss, validation_items = trainer.ema.ema.eval().loss(batch)
    assert float(validation_items["dis_loss"]) == 0 and bool(torch.isfinite(validation_loss).all())
    for module in (model, trainer.ema.ema):
        assert all(bool(torch.isfinite(v).all()) for v in module.state_dict().values())
    for state in trainer.optimizer.state.values():
        assert all(not torch.is_tensor(v) or bool(torch.isfinite(v).all()) for v in state.values())

    checkpoint = {
        "kind": "engineering_partial_training_snapshot_not_resume_verified", "model": None,
        "ema": deepcopy(trainer.ema.ema).cpu().float(),
        "live_student_state": cpu_tree(model.student_model.state_dict()),
        "live_projector_state": cpu_tree(model.projector.state_dict()),
        "optimizer": cpu_tree(trainer.optimizer.state_dict()), "scaler": trainer.scaler.state_dict(),
        "rng": rng_get(), "progress": counters, "train_args": vars(trainer.args),
        "frkd_variant": model.frkd_variant, "full_resume_supported": False,
        "dataloader_iterator_and_augmentation_restore_verified": False,
    }
    checkpoint_path = run / "engineering_checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)
    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert loaded["frkd_variant"] == model.frkd_variant and loaded["optimizer"]["state"]
    assert loaded["ema"].teacher_model is None
    assert all(torch.equal(v.cpu(), loaded["live_student_state"][k]) for k, v in model.student_model.state_dict().items())
    assert all(torch.equal(v.cpu(), loaded["live_projector_state"][k]) for k, v in model.projector.state_dict().items())

    # Export the EMA ordinary student, at FP32, so stripping introduces no rounding claim.
    clone = deepcopy(trainer.ema.ema).cpu().float().eval()
    ordinary = clone.finalize_student()
    ordinary.end2end = False
    for k, value in ordinary.state_dict().items():
        assert torch.equal(value, trainer.ema.ema.student_model.state_dict()[k].cpu())
    x = batch["img"][:2].detach().cpu().float()
    with torch.no_grad(): before = ordinary(x)[0].clone()
    ordinary.args = {**vars(trainer.args), "distill_model": None, "dis": 0.}
    student_path = run / "student_ema_fp32.pt"
    torch.save({"model": ordinary, "ema": None, "train_args": ordinary.args,
                "kind": "Train_only_short_integration_student_not_accuracy_selected"}, student_path)
    restored = torch.load(student_path, map_location="cpu", weights_only=False)["model"].float().eval()
    assert not any("teacher_model" in k or "projector" in k for k in restored.state_dict())
    with torch.no_grad(): after = restored(x)[0]
    assert torch.equal(before, after)
    return {"negative_probe": negative_result, "validation_kd_zero_on_train_batch": True,
            "validation_data_split": "Train-only; no validation metrics",
            "ema_teacher_removed": True, "ema_updates": trainer.ema.updates,
            "checkpoint": str(checkpoint_path.relative_to(HERE)), "checkpoint_sha256": sha(checkpoint_path),
            "checkpoint_has_live_student_projector_optimizer_scaler_rng_progress": True,
            "full_resume_supported": False, "full_resume_verified": False,
            "student": str(student_path.relative_to(HERE)), "student_sha256": sha(student_path),
            "student_weight_and_output_exact": True, "student_reference": "EMA student, FP32",
            "output_max_abs_difference": float((before-after).abs().max())}


def aggregate(rows, attempts):
    result = {"batches": len(rows), "empty_gt_batches": sum(r["diagnostics"]["gt_count"] == 0 for r in rows),
              "levels": {}, "performance": {}, "size_bins": {}}
    for layer in range(3):
        observations = [r["diagnostics"]["levels"][layer]["batch"] for r in rows]
        item = {key: summary(o[key] for o in observations) for key in ("Z", "Q", "rho", "Msum", "positive_positions")}
        item["KD_loss"] = summary(r["levels"][layer]["loss"] for r in rows)
        item["KD_grad_norm"] = summary(r["levels"][layer]["kd_grad_norm_unscaled"] for r in rows)
        for field in ("student_kd_grad_norm", "projector_kd_grad_norm", "a2_reference_loss"):
            item[field] = summary(r["levels"][layer][field] for r in rows)
        geometry = [o["teacher_geometry"] for o in observations]
        item["teacher_geometry"] = {key: summary(o[key] for o in geometry) for key in (
            "invalid_geometry_positions", "invalid_geometry_supported_positions",
            "invalid_geometry_supported_fraction", "invalid_geometry_supported_Ma_mass",
            "invalid_geometry_supported_Ma_fraction_of_Z")}
        item["det_loss_global"] = summary(r["det_loss"] for r in rows)
        item["det_grad_norm_global"] = summary(r["det_grad_norm"] for r in rows)
        item["rho_lt_0p01_fraction"] = sum(o["rho"] is not None and o["rho"] < .01 for o in observations) / len(observations)
        item["high_a_low_q_fraction_of_Ma"] = summary(o["high_score_low_quality"]["fraction_of_Ma_mass"] for o in observations)
        for presence in ("positive", "empty"):
            images = [o for r in rows for o in r["diagnostics"]["levels"][layer]["images"]
                      if (o["gt_count"] > 0) == (presence == "positive")]
            item[presence + "_images"] = {key: summary(o[key] for o in images) for key in ("rho", "Z", "Q", "Msum")}
        result["levels"][str(layer+3)] = item
    for name in SIZE_BINS:
        objects = [o for r in rows for o in r["diagnostics"]["gt_records"] if o["size_bin"] == name]
        result["size_bins"][name] = {"observations": len(objects), "d640": summary(o["d640"] for o in objects),
            "rho": {str(i+3): summary(o["levels"][i]["rho"] for o in objects) for i in range(3)},
            "q_mean_single_GT_diagnostic": {str(i+3): summary(o["levels"][i]["q_supported"]["mean"] for o in objects) for i in range(3)},
            "executed_global_q_mean": {str(i+3): summary(o["levels"][i]["executed_global_q_on_object_support"]["mean"] for o in objects) for i in range(3)}}
    for key in ("det_loss", "kd_loss", "kd_grad_norm", "det_grad_norm", "forward_ms", "backward_ms", "loader_ms", "quality_functions_ms", "diagnostic_ms", "allocated_bytes"):
        result["performance"][key] = summary(r[key] for r in rows)
    result["performance"]["optimizer_window_ms"] = summary(a["window_ms"] for a in attempts)
    result["performance"]["successful_optimizer_call_ms"] = summary(a["optimizer_call_ms"] for a in attempts if a["success"])
    return result


def run_variant(variant, config, manifest, base_run, reference_hashes):
    run = base_run / variant
    amp_record = {}
    overrides = {**config, "name": variant, "project": str(base_run)}
    with patch("ultralytics.engine.trainer.check_amp", side_effect=local_amp_checker(amp_record, manifest, base_run/(variant+"_amp_preflight.json"))), \
         patch("ultralytics.data.utils.check_font", return_value=None):
        trainer = FRKDTrainer(overrides=overrides, variant=variant)
        trainer._setup_train()
    model = trainer.model
    assert trainer.amp and trainer.scaler.is_enabled() and trainer.accumulate == 8
    assert len(trainer.train_loader.dataset) == len(trainer.test_loader.dataset) == 64
    assert set(trainer.train_loader.dataset.im_files) == set(trainer.test_loader.dataset.im_files)
    assert all(str(HERE) in p for p in trainer.train_loader.dataset.im_files)
    assert not trainer.data.get("test")
    trainer.epoch = 0
    trainer._model_train()
    teacher_before = state_hash(model.teacher_model)
    ema_before = state_hash(trainer.ema.ema)
    student_before, projector_before = state_hash(model.student_model), state_hash(model.projector)
    initial = {"student": student_before, "projector": projector_before, "teacher": teacher_before}
    if reference_hashes:
        assert initial == reference_hashes["initial"], "Different variant initialization"
    original_student = torch.load(config["model"], map_location="cpu", weights_only=False)["model"].float()
    assert all(torch.equal(v.cpu(), original_student.state_dict()[k]) for k, v in model.student_model.state_dict().items())
    del original_student
    dump(run / "initialization.json", initial)
    dump(run / "amp_preflight.json", amp_record)
    dump(run / "effective_optimizer.json", {"accumulate": trainer.accumulate,
        "groups": [{k: v for k, v in g.items() if k != "params"} for g in trainer.optimizer.param_groups]})
    parameter = next(p for p in model.projector.parameters() if p.requires_grad)
    parameters = [p for p in model.parameters() if p.requires_grad]
    teacher_capture = {}
    capture_handle = model.teacher_model.model[-1].register_forward_hook(lambda m, a, out: teacher_capture.update(raw=out))
    time_parts = defaultdict(float)
    level_graphs = []
    level_base_losses = []
    rows, attempts = [], []
    input_hashes = []
    counters = {"micro_batches_attempted": 0, "forwards_completed": 0, "micro_batches": 0, "backwards": 0, "optimizer_attempts": 0,
                "successful_updates": 0, "amp_skips": 0, "scaled_nonfinite_attempts": 0,
                "unscaled_component_nan_inf": 0, "empty_gt_batches": 0,
                "loop_epoch_clock": 0, "full_epochs_claimed": False}
    dump(run / "progress.json", counters)
    iterator = iter(trainer.train_loader)
    torch.manual_seed(42); torch.cuda.manual_seed_all(42); random.seed(42); np.random.seed(42)
    trainer.optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    window_start = time.perf_counter()
    snapshot_batches = []
    try:
        with ExitStack() as stack:
            for function_name in ("prepare_gt", "teacher_classification_scores", "decode_teacher_boxes", "foreground_weights", "level_loss"):
                original = getattr(model_module, function_name)
                def timed(*args, _function=original, _name=function_name, **kwargs):
                    torch.cuda.synchronize(); start = time.perf_counter()
                    result = _function(*args, **kwargs)
                    if _name == "level_loss": level_graphs.append(result[0])
                    torch.cuda.synchronize(); time_parts[_name] += (time.perf_counter()-start)*1000
                    if _name == "level_loss":
                        with torch.no_grad():
                            baseline, _ = _function(*args[:4], None, "A2")
                        level_base_losses.append(float(baseline))
                    return result
                # A Mock with side_effect records every tensor argument and
                # retains all previous batches/feature graphs until loop exit.
                # A plain replacement preserves timing without call history.
                stack.enter_context(patch.object(model_module, function_name, new=timed))
            for micro in range(160):
                time_parts.clear()
                level_graphs.clear()
                level_base_losses.clear()
                begin = time.perf_counter()
                try: raw_batch = next(iterator)
                except StopIteration:
                    iterator = iter(trainer.train_loader); raw_batch = next(iterator)
                loader_ms = (time.perf_counter()-begin)*1000
                fingerprint = batch_hash(raw_batch); input_hashes.append(fingerprint)
                if reference_hashes and micro < len(reference_hashes["input_hashes"]):
                    assert fingerprint == reference_hashes["input_hashes"][micro], f"Augmentation mismatch at micro {micro}"
                # Diagnostics/forward must not perturb augmentation RNG for later batches.
                augmentation_rng = rng_get()
                batch = trainer.preprocess_batch(raw_batch)
                input_record = persist_before_forward(run, micro, raw_batch, batch, fingerprint)
                counters["micro_batches_attempted"] += 1
                dump(run / "progress.json", counters)
                torch.cuda.synchronize(); begin = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.float16): losses, items = model(batch)
                counters["forwards_completed"] += 1
                torch.cuda.synchronize(); forward_ms = (time.perf_counter()-begin)*1000
                det, kd = losses[:-1].sum(), losses[-1]
                gd = torch.autograd.grad(det, parameters, retain_graph=True, allow_unused=True)
                det_parts = component_norms(gd, parameters, model)
                det_grad = det_parts["total"]; del gd
                gk = torch.autograd.grad(kd, parameters, retain_graph=True, allow_unused=True)
                kd_parts = component_norms(gk, parameters, model)
                kd_grad = kd_parts["total"]; del gk
                layer_gradients = []
                for term in level_graphs:
                    gradients = torch.autograd.grad(term*model.dis*len(batch["img"]), parameters, retain_graph=True, allow_unused=True)
                    layer_gradients.append(component_norms(gradients, parameters, model)); del gradients
                torch.cuda.synchronize(); begin = time.perf_counter()
                trainer.scaler.scale(losses.sum()).backward()
                torch.cuda.synchronize(); backward_ms = (time.perf_counter()-begin)*1000
                counters["micro_batches"] += 1; counters["backwards"] += 1
                assert not model.teacher_model.training and all(p.grad is None for p in model.teacher_model.parameters())
                torch.cuda.synchronize(); begin = time.perf_counter()
                diagnostics = analyze_teacher_batch(batch, teacher_capture["raw"], model.teacher_model.model[-1])
                torch.cuda.synchronize(); diagnostic_ms = (time.perf_counter()-begin)*1000
                levels = [{k: float(v) if torch.is_tensor(v) else v for k, v in d.items() if not isinstance(v, dict)} for d in model.last_frkd_stats]
                for level, gradient, base_loss in zip(levels, layer_gradients, level_base_losses):
                    level.update(kd_grad_norm_unscaled=gradient["total"], student_kd_grad_norm=gradient["student"],
                                 projector_kd_grad_norm=gradient["projector"], a2_reference_loss=base_loss,
                                 loss_relative_to_same_feature_A2=level["loss"]/base_loss if base_loss>0 else None)
                for level, diagnostic in zip(levels, diagnostics["levels"]):
                    assert math.isclose(level["Z"], diagnostic["batch"]["Z"], rel_tol=2e-6, abs_tol=1e-10)
                    if level["Q"] is not None:
                        assert math.isclose(level["Q"], diagnostic["batch"]["Q"], rel_tol=2e-6, abs_tol=1e-10)
                        assert math.isclose(level["effective_mass_a3"], level["effective_mass_a4"], rel_tol=3e-6, abs_tol=1e-10)
                    level["diagnostic_Q"] = diagnostic["batch"]["Q"]
                    level["diagnostic_rho"] = diagnostic["batch"]["rho"]
                    level["teacher_geometry"] = diagnostic["batch"]["teacher_geometry"]
                if diagnostics["gt_count"] == 0: counters["empty_gt_batches"] += 1
                row = {"micro": micro, "batch_sha256": fingerprint,
                       "files": [str(Path(p).relative_to(HERE)) for p in batch["im_file"]],
                       "det_loss": float(det.detach())/len(batch["img"]), "kd_loss": float(items["dis_loss"]),
                       "det_grad_norm": det_grad, "kd_grad_norm": kd_grad,
                       "det_gradient_components": det_parts, "KD_gradient_components": kd_parts,
                       "teacher_all_grad_none": all(p.grad is None for p in model.teacher_model.parameters()),
                       "forward_ms": forward_ms, "backward_ms": backward_ms, "loader_ms": loader_ms,
                       "quality_functions_ms": sum(time_parts.values()), "function_ms": dict(time_parts),
                       "diagnostic_ms": diagnostic_ms, "allocated_bytes": torch.cuda.memory_allocated(),
                       "levels": levels, "diagnostics": diagnostics, "nan_inf_loss_or_component_gradients": 0}
                rows.append(row)
                with (run / "batches.jsonl").open("a") as f: f.write(json.dumps(row, allow_nan=False)+"\n")
                if micro == 0:
                    paths = save_diagnostic(batch, teacher_capture["raw"], model.teacher_model.model[-1], run / "diagnostic_images", 2)
                    dump(run / "first_batch_gate.json", {"forward_backward_passed": True,
                        "before_any_optimizer_step": True, "det_grad_norm": det_grad, "kd_grad_norm": kd_grad,
                        "gt_after_augmentation": batch["bboxes"].detach().cpu().tolist(), "figures": paths})
                if (micro+1) % trainer.accumulate == 0:
                    trainer.scaler.unscale_(trainer.optimizer)
                    grads = [p.grad for p in parameters if p.grad is not None]
                    finite = bool(torch.stack([torch.isfinite(g).all() for g in grads]).all())
                    scale_before = trainer.scaler.get_scale(); step_before = scalar_step(trainer.optimizer, parameter)
                    begin = time.perf_counter()
                    # Preserve non-finite scaled gradients for GradScaler's normal skip mechanism.
                    norm_before_clip = float(torch.nn.utils.clip_grad_norm_(parameters, 10.)) if finite else None
                    counters["optimizer_attempts"] += 1
                    dump(run / "progress.json", counters)
                    trainer.scaler.step(trainer.optimizer); trainer.scaler.update()
                    scale_after = trainer.scaler.get_scale(); success = scale_after >= scale_before
                    step_after = scalar_step(trainer.optimizer, parameter)
                    assert success == finite and step_after-step_before == int(success)
                    if success:
                        ema_previous = {k: v.clone() for k,v in trainer.ema.ema.state_dict().items() if v.is_floating_point()} if counters["successful_updates"]==0 else None
                        trainer.ema.update(model); counters["successful_updates"] += 1
                        assert trainer.ema.ema.teacher_model is None
                        assert not any(k.startswith("teacher_model.") for k in trainer.ema.ema.state_dict())
                        if ema_previous is not None:
                            decay = trainer.ema.decay(trainer.ema.updates)
                            live = model.state_dict()
                            ema_error = max(float((v-torch.lerp(ema_previous[k],live[k],1-decay)).abs().max())
                                for k,v in trainer.ema.ema.state_dict().items() if k in ema_previous)
                            assert ema_error <= 2e-6
                            dump(run / "first_EMA_update_check.json", {"updates":trainer.ema.updates,
                                "teacher_absent":True,"all_floating_tensors_compared":len(ema_previous),
                                "max_abs_error_against_native_lerp":ema_error,"decay":decay})
                    else:
                        counters["amp_skips"] += 1; counters["scaled_nonfinite_attempts"] += 1
                    torch.cuda.synchronize()
                    update_ms = (time.perf_counter()-begin)*1000
                    attempt = {"attempt": counters["optimizer_attempts"], "success": success,
                        "success_count": counters["successful_updates"], "scale_before": scale_before, "scale_after": scale_after,
                        "adam_step_before": step_before, "adam_step_after": step_after, "norm_before_clip": norm_before_clip,
                        "EMA_updates": trainer.ema.updates,
                        "optimizer_call_ms": update_ms, "window_ms": (time.perf_counter()-window_start)*1000}
                    attempts.append(attempt)
                    with (run / "optimizer_attempts.jsonl").open("a") as f: f.write(json.dumps(attempt)+"\n")
                    trainer.optimizer.zero_grad(set_to_none=True)
                    window_start = time.perf_counter()
                    dump(run / "progress.json", counters)
                    print(variant, "update", counters["successful_updates"], "attempt", counters["optimizer_attempts"], "scale", scale_after, flush=True)
                rng_set(augmentation_rng)
                level_graphs.clear()
                dump(run / "progress.json", counters)
                if (micro+1) % 8 == 0:
                    print(variant, "micro", micro+1, "successful", counters["successful_updates"], flush=True)
                if counters["successful_updates"] == 10: break
                del losses, det, kd, raw_batch
        assert counters["successful_updates"] == 10, "Bounded attempt budget exhausted"
        assert trainer.ema.updates == 10
        assert state_hash(model.teacher_model) == teacher_before
        assert state_hash(model.student_model) != student_before and state_hash(model.projector) != projector_before
        assert trainer.ema.ema.teacher_model is None and state_hash(trainer.ema.ema) != ema_before
        peak = {"allocated_bytes": torch.cuda.max_memory_allocated(), "reserved_bytes": torch.cuda.max_memory_reserved()}
        # Profile a pure repeated quality computation, no extra training update.
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                with torch.no_grad(): analyze_teacher_batch(batch, teacher_capture["raw"], model.teacher_model.model[-1])
            events = prof.key_averages()
            profile = [{"name": e.key, "count": e.count, "self_cpu_ms": e.self_cpu_time_total/1000,
                        "cpu_total_ms": e.cpu_time_total/1000} for e in events if e.key in {"aten::item", "aten::_local_scalar_dense"}]
            prof.export_chrome_trace(str(run / "quality_cpu_profile.json"))
        except Exception as exc:
            profile = {"profiling_error": repr(exc)}
        negative = negative_view(manifest, run)
        artifacts = lifecycle(trainer, batch, negative, run, counters)
        result = {"status": "passed", "variant": variant, "counters": counters, "amp_preflight": amp_record,
                  "initial": initial, "input_hashes": input_hashes, "teacher_state_unchanged": True,
                  "student_and_projector_changed": True, "peak_memory": peak, "quality_cpu_profile": profile,
                  "EMA": {"updates": trainer.ema.updates, "teacher_absent": trainer.ema.ema.teacher_model is None,
                          "initial_state_sha256": ema_before, "final_state_sha256": state_hash(trainer.ema.ema)},
                  "aggregate": aggregate(rows, attempts), "lifecycle": artifacts,
                  "batches_file": str((run/"batches.jsonl").relative_to(HERE)),
                  "attempts_file": str((run/"optimizer_attempts.jsonl").relative_to(HERE))}
        dump(run / "result.json", result)
        return result
    except Exception:
        dump(run / "failure.json", {"traceback": traceback.format_exc(), "counters": counters})
        raise
    finally:
        capture_handle.remove()
        model._teacher_feats.clear(); model._student_feats.clear(); teacher_capture.clear()
        for loader in (trainer.train_loader, trainer.test_loader):
            if hasattr(loader, "close"): loader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    args = parser.parse_args()
    verify_library_contract()
    torch.set_num_threads(4)
    if not torch.cuda.is_available(): raise RuntimeError("RTX4060 CUDA is required; no CPU fallback")
    stamp = datetime.now(timezone.utc).strftime("geometry_retest_%Y%m%dT%H%M%SZ")
    base_run = HERE / "runs" / stamp
    base_run.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((HERE/"train_subset_manifest.json").read_text())
    source = ROOT/"experiments/E06_distillation/runs/20261023T034325Z_s42_KD1_f1347d/train.yaml"
    config = YAML.load(source)
    config.update(model=str(ROOT/"experiments/E05_yolo26n/runs/20261023T023231Z_s42_90bcea/init.pt"),
        data=str(HERE/"dataset.train-only.yaml"), project=str(base_run), epochs=20, patience=100,
        warmup_epochs=0., cos_lr=False, lrf=1., close_mosaic=0, workers=0, val=False, plots=False,
        save=False, exist_ok=False, channels_last=False, compile=False)
    config["nbs"] = 64
    assert sha(config["model"]) == "c3da7bd3f2ef6107640c36e8fb34dcef304b195f3115b958612cef711e062710"
    assert sha(config["distill_model"]) == "285c198aff043fe7e7486515dbdc1a2cc02db5daf9a0f55f8ce3c6cabf2743ac"
    YAML.save(base_run/"integration_config.yaml", {"scope": "bounded geometry-repaired integration; no epoch training/evaluation", "native_setup": config,
        "control": {"successful_updates_per_variant": 10, "max_microbatches_per_variant": 160,
            "accumulate": 8, "micro_loss_divide_by_accumulate": False,
            "lr_schedule": "fixed lr0; no warmup/scheduler/criterion epoch update in controlled loop",
            "ema": "update only after successful scaler step; differs from native attempted-step EMA",
            "same_augmentation_rng": "live native loaders, isolate diagnostic RNG effects and verify per-micro tensor SHA",
            "local_patches": ["trainer.check_amp local real Train FP32/AMP check", "data.utils.check_font no download"],
            "formal_training_started": False, "val_test_metrics_run": False}})
    shutil.copy2(base_run/"integration_config.yaml", HERE/"integration_retest_config.yaml")
    for path in list((HERE/"frkd").glob("*.py"))+list((HERE/"tests").glob("*.py"))+list(HERE.glob("integration_*.py")):
        dest=base_run/"source"/path.relative_to(HERE);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    results = {"status": "running", "run_directory": str(base_run.relative_to(HERE)), "variants": {},
        "config": str((base_run/"integration_config.yaml").relative_to(HERE)), "subset_manifest": "train_subset_manifest.json",
        "library_contract": verify_library_contract(), "formal_training_started": False,
        "val_test_metrics_run": False, "full_resume_supported": False,
        "source_sha256": {str(p.relative_to(HERE)):sha(p) for p in HERE.glob("integration_*.py")}}
    dump(HERE/"integration_retest_results.json", results)
    dump(base_run/"integration_results.json", results)
    with (HERE/".integration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        reference = None
        for variant in ("A2", "A3", "A4"):
            try:
                result = run_variant(variant, config, manifest, base_run, reference)
                results["variants"][variant] = result
                if reference is None: reference = result
            except Exception:
                results["variants"][variant] = {"status": "failed", "traceback": traceback.format_exc()}
                for remaining in ("A2","A3","A4"):
                    results["variants"].setdefault(remaining,{"status":"not_run_after_failure"})
                dump(HERE/"integration_retest_results.json", results);dump(base_run/"integration_results.json",results)
                break
            dump(HERE/"integration_retest_results.json", results)
            dump(base_run/"integration_results.json", results)
            torch.cuda.empty_cache()
    results["status"] = "passed" if all(r["status"] == "passed" for r in results["variants"].values()) else "failed"
    dump(HERE/"integration_retest_results.json", results)
    dump(base_run/"integration_results.json", results)
    print(json.dumps({"status": results["status"], "run_directory": str(base_run)}), flush=True)
    if results["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__": main()
