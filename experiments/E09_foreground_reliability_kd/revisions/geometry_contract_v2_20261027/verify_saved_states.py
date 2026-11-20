"""CPU-only, read-only audit of the completed bounded geometry retest states.

No inference, backward, optimizer step, resume, Val/Test data access or CUDA
execution is performed. Only this new revision's verification JSON is written.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any


REVISION = Path(__file__).resolve().parent
E09 = REVISION.parents[1]
RUN = E09 / "runs" / "geometry_retest_20261027T093447Z"
EXPECTED_INIT_SHA = "c3da7bd3f2ef6107640c36e8fb34dcef304b195f3115b958612cef711e062710"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Explicitly audit the three completed saved states on CPU")
    args = parser.parse_args()
    if not args.verify:
        parser.error("Use --verify; no training or resume is supported by this script")
    destination = REVISION / "saved_state_verification.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    # Establish E09's existing cache/temp/config policy before importing torch
    # explicitly, and prevent this process from acquiring any CUDA device.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.path.insert(0, str(E09))
    import integration_run as setup
    import numpy as np
    import torch
    from ultralytics.nn.distill_model import DistillationModel
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import YAML

    torch.set_num_threads(4)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU-only audit must not initialize CUDA")
    actual_config_path = RUN / "integration_config.yaml"
    config = YAML.load(actual_config_path)["native_setup"]
    init_path = Path(config["model"]).resolve()
    init_before = sha256(init_path)
    if init_before != EXPECTED_INIT_SHA:
        raise ValueError("Actual run did not use the audited E05 original init SHA")
    input_paths = [actual_config_path, init_path]
    for variant in ("A2", "A3", "A4"):
        input_paths.extend(RUN / variant / name for name in (
            "result.json", "engineering_checkpoint.pt", "student_ema_fp32.pt",
            "initialization.json", "optimizer_attempts.jsonl", "first_EMA_update_check.json", "progress.json"))
    input_sha_before = {str(path): sha256(path) for path in input_paths}
    initial_payload = torch.load(init_path, map_location="cpu", weights_only=False)
    initial_model = (initial_payload.get("ema") or initial_payload.get("model"))
    if not isinstance(initial_model, DetectionModel) or isinstance(initial_model, DistillationModel):
        raise ValueError("E05 original init must contain an ordinary DetectionModel")
    initial_model = initial_model.cpu().float()
    initial_parameters = {name: value.detach().clone() for name, value in initial_model.named_parameters()}

    def finite_tree(value: Any, name: str = "root") -> list[str]:
        failures = []
        if torch.is_tensor(value):
            if value.device.type != "cpu" or not bool(torch.isfinite(value).all()):
                failures.append(name)
        elif isinstance(value, np.ndarray):
            if not bool(np.isfinite(value).all()):
                failures.append(name)
        elif isinstance(value, dict):
            for key, child in value.items():
                failures.extend(finite_tree(child, f"{name}.{key}"))
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                failures.extend(finite_tree(child, f"{name}[{index}]"))
        elif isinstance(value, float) and not math.isfinite(value):
            failures.append(name)
        return failures

    def state_hash(state: dict[str, Any]) -> str:
        digest = hashlib.sha256()
        for name, value in sorted(state.items()):
            array = value.detach().cpu().contiguous().numpy()
            digest.update(name.encode())
            digest.update(str(array.dtype).encode())
            digest.update(array.tobytes())
        return digest.hexdigest()

    def parameter_deltas(state: dict[str, Any]) -> dict[str, Any]:
        changed_tensors, changed_elements, elements = 0, 0, 0
        max_abs, sum_squared = 0.0, 0.0
        per_tensor = []
        for name, initial in initial_parameters.items():
            if name not in state or state[name].shape != initial.shape:
                raise ValueError(f"Saved student is incompatible with initial named parameter: {name}")
            current = state[name].detach().cpu().double()
            if not bool(torch.isfinite(current).all()):
                raise ValueError(f"Saved student parameter is non-finite: {name}")
            delta = current - initial.double()
            number_changed = int((delta != 0).sum())
            count = delta.numel()
            maximum = float(delta.abs().max()) if count else 0.0
            squared = float(delta.square().sum())
            changed_tensors += number_changed > 0
            changed_elements += number_changed
            elements += count
            max_abs = max(max_abs, maximum)
            sum_squared += squared
            per_tensor.append({"name": name, "elements": count, "changed_elements": number_changed,
                               "max_abs_delta": maximum, "rms_delta": math.sqrt(squared / count) if count else 0.0})
        return {"named_parameter_tensors": len(initial_parameters), "named_parameter_elements": elements,
                "changed_parameter_tensors": changed_tensors, "changed_parameter_elements": changed_elements,
                "max_abs_delta": max_abs, "rms_delta_all_named_parameter_elements": math.sqrt(sum_squared / elements),
                "rms_delta_changed_elements": math.sqrt(sum_squared / changed_elements) if changed_elements else 0.0,
                "scope": "Actual named parameters only; running_mean/running_var/num_batches_tracked buffers are excluded",
                "per_tensor": per_tensor}

    groups = {}
    all_checks = []
    for variant in ("A2", "A3", "A4"):
        directory = RUN / variant
        result = json.loads((directory / "result.json").read_text())
        progress_record = json.loads((directory / "progress.json").read_text())
        attempts = [json.loads(line) for line in (directory / "optimizer_attempts.jsonl").read_text().splitlines() if line.strip()]
        first_ema = json.loads((directory / "first_EMA_update_check.json").read_text())
        checkpoint_path, export_path = directory / "engineering_checkpoint.pt", directory / "student_ema_fp32.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        export = torch.load(export_path, map_location="cpu", weights_only=False)
        ordinary, ema = export["model"], checkpoint["ema"]
        live_student, live_projector = checkpoint["live_student_state"], checkpoint["live_projector_state"]
        live_delta, exported_delta = parameter_deltas(live_student), parameter_deltas(ordinary.state_dict())
        live_student_sha, live_projector_sha = state_hash(live_student), state_hash(live_projector)
        ema_sha = setup.state_hash(ema)
        optimizer = checkpoint["optimizer"]
        steps = {str(index): float(state["step"]) for index, state in optimizer["state"].items()}
        used_ids = set(optimizer["state"])
        grouped_ids = [index for group in optimizer["param_groups"] for index in group["params"]]
        projection_structure_matches = (set(live_projector) == set(ema.projector.state_dict())
            and all(value.shape == ema.projector.state_dict()[key].shape for key, value in live_projector.items()))
        ordinary_state, ema_student_state = ordinary.state_dict(), ema.student_model.state_dict()
        export_exact = (set(ordinary_state) == set(ema_student_state)
            and all(torch.equal(value, ema_student_state[key]) for key, value in ordinary_state.items()))
        nonfinite = {
            "live_student": finite_tree(live_student), "live_projector": finite_tree(live_projector),
            "ema": finite_tree(ema.state_dict()), "ordinary_export": finite_tree(ordinary_state),
            "optimizer": finite_tree(optimizer), "scaler": finite_tree(checkpoint["scaler"]),
            "rng": finite_tree(checkpoint["rng"]), "progress": finite_tree(checkpoint["progress"]),
        }
        rng = checkpoint["rng"]
        rng_components = {
            "python_state": isinstance(rng, tuple) and len(rng) == 4 and isinstance(rng[0], tuple),
            "numpy_state": isinstance(rng[1], tuple) and isinstance(rng[1][1], np.ndarray),
            "torch_cpu_state": torch.is_tensor(rng[2]) and rng[2].device.type == "cpu" and rng[2].dtype == torch.uint8,
            "torch_cuda_states_serialized_as_cpu_tensors": isinstance(rng[3], list) and len(rng[3]) > 0 and all(torch.is_tensor(v) and v.device.type == "cpu" and v.dtype == torch.uint8 for v in rng[3]),
        }
        checks = {
            "result_is_completed_passed": result["status"] == "passed",
            "checkpoint_file_sha_matches_run_record": sha256(checkpoint_path) == result["lifecycle"]["checkpoint_sha256"],
            "export_file_sha_matches_run_record": sha256(export_path) == result["lifecycle"]["student_sha256"],
            "student_named_parameters_really_changed": live_delta["changed_parameter_tensors"] > 0 and live_delta["changed_parameter_elements"] > 0,
            "live_student_state_differs_from_initial_record": live_student_sha != result["initial"]["student"],
            "live_projector_state_differs_from_initial_record": live_projector_sha != result["initial"]["projector"],
            "live_projector_shapes_match_training_projection_structure": projection_structure_matches,
            "live_projector_parameter_elements_517888": sum(value.numel() for value in live_projector.values()) == 517888,
            "optimizer_used_parameter_steps_all_10": bool(steps) and all(step == 10.0 for step in steps.values()),
            "optimizer_state_ids_belong_to_unique_groups": used_ids <= set(grouped_ids) and len(grouped_ids) == len(set(grouped_ids)),
            "all_saved_numeric_states_finite_and_on_cpu": not any(nonfinite.values()),
            "scaler_scale_1024": checkpoint["scaler"].get("scale") == 1024.0,
            "progress_matches_all_saved_records": checkpoint["progress"] == result["counters"] == progress_record,
            "progress_exact_128_backward_16_attempt_10_success_6_skip": all(checkpoint["progress"][key] == value for key, value in {
                "backwards": 128, "optimizer_attempts": 16, "successful_updates": 10, "amp_skips": 6}.items()),
            "ema_update_evidence_is_10": result["EMA"]["updates"] == result["lifecycle"]["ema_updates"] == attempts[-1]["EMA_updates"] == 10,
            "first_ema_numerical_check_passed": first_ema["updates"] == 1 and first_ema["teacher_absent"] and first_ema["max_abs_error_against_native_lerp"] <= 2e-6,
            "final_ema_state_hash_matches_record": ema_sha == result["EMA"]["final_state_sha256"],
            "ema_has_no_teacher": ema.teacher_model is None and not any(key.startswith("teacher_model.") for key in ema.state_dict()),
            "ordinary_detection_model_type": isinstance(ordinary, DetectionModel) and not isinstance(ordinary, DistillationModel),
            "ordinary_no_teacher_projector": not any("teacher_model" in key or "projector" in key for key in ordinary_state) and not hasattr(ordinary, "teacher_model") and not hasattr(ordinary, "projector"),
            "ordinary_nano_parameter_count_2504190": sum(value.numel() for value in ordinary.parameters()) == 2504190,
            "export_exactly_equals_saved_ema_student": export_exact,
            "rng_components_present": all(rng_components.values()),
            "partial_snapshot_kind_and_no_resume_claim": checkpoint["kind"] == "engineering_partial_training_snapshot_not_resume_verified" and checkpoint["full_resume_supported"] is False and checkpoint["dataloader_iterator_and_augmentation_restore_verified"] is False,
            "variant_matches": checkpoint["frkd_variant"] == result["variant"] == variant,
            "no_cuda_initialized": not torch.cuda.is_initialized(),
        }
        all_checks.extend(checks.values())
        groups[variant] = {
            "checks": checks, "passed": all(checks.values()),
            "live_student_parameter_delta_from_E05_init": live_delta,
            "exported_ema_student_parameter_delta_from_E05_init": exported_delta,
            "computed_state_sha256": {"live_student": live_student_sha,
                                      "live_projector": live_projector_sha, "ema": ema_sha},
            "live_projector_final_hash_provenance": {
                "dedicated_live_projector_final_hash_in_result": None,
                "checkpoint_file_sha_matches_result": checks["checkpoint_file_sha_matches_run_record"],
                "run_lifecycle_reload_field": result["lifecycle"]["checkpoint_has_live_student_projector_optimizer_scaler_rng_progress"],
                "limitation": "Original run did not separately persist a final live-projector state hash. This audit computes it from the recorded-checksum-matching checkpoint; it is not an independent comparison against a nonexistent final-live hash."},
            "optimizer": {"used_parameter_state_count": len(steps), "group_parameter_count": len(grouped_ids),
                          "step_values": sorted(set(steps.values())), "steps_by_state_id": steps},
            "scaler": checkpoint["scaler"], "numeric_failures": nonfinite,
            "progress": checkpoint["progress"], "rng_components": rng_components,
            "ema_updates_evidence": {"result": result["EMA"]["updates"],
                                     "last_optimizer_attempt": attempts[-1]["EMA_updates"],
                                     "successful_updates_in_snapshot_progress": checkpoint["progress"]["successful_updates"],
                                     "native_ModelEMA_update_counter_present_in_payload": hasattr(ema, "updates"),
                                     "limitation": "EMA module state and successful-update evidence are saved, but the native ModelEMA container/update counter is not a standalone serialized object; full resume remains unsupported."},
            "ordinary_type": f"{type(ordinary).__module__}.{type(ordinary).__name__}",
            "ordinary_parameter_count": sum(value.numel() for value in ordinary.parameters()),
            "no_new_forward_or_output_equivalence_test_run": True,
            "prior_run_recorded_output_equivalence_only": result["lifecycle"]["output_max_abs_difference"],
        }
        del checkpoint, export, ordinary, ema

    input_sha_after = {str(path): sha256(path) for path in input_paths}
    changed_inputs = [name for name, value in input_sha_before.items() if input_sha_after[name] != value]
    all_checks.append(not changed_inputs and sha256(init_path) == EXPECTED_INIT_SHA)
    report = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "run": str(RUN.relative_to(E09)), "passed": all(all_checks),
        "scope": "CPU-only independent audit of saved partial-training states and actual named-parameter changes; no inference, training, restore or accuracy claim",
        "initial_weight": {"path": str(init_path), "sha256_before": init_before,
                           "sha256_after": sha256(init_path), "named_parameter_tensors": len(initial_parameters),
                           "named_parameter_elements": sum(value.numel() for value in initial_parameters.values())},
        "input_sha256_before": input_sha_before, "input_sha256_after": input_sha_after,
        "changed_input_files": changed_inputs, "groups": groups,
        "full_resume_attempted": False, "full_resume_supported": False, "full_resume_verified": False,
        "model_forward_calls": 0, "backward_calls": 0, "optimizer_step_calls": 0,
        "CUDA_initialized": torch.cuda.is_initialized(), "original_Val_Test_media_or_labels_read": False,
        "source_script_sha256": sha256(Path(__file__)),
    }
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": report["passed"], "output": str(destination),
                      "source_weight_unchanged": not changed_inputs,
                      "groups": {variant: {"passed": row["passed"],
                        "changed_parameter_tensors": row["live_student_parameter_delta_from_E05_init"]["changed_parameter_tensors"],
                        "changed_parameter_elements": row["live_student_parameter_delta_from_E05_init"]["changed_parameter_elements"],
                        "max_abs_delta": row["live_student_parameter_delta_from_E05_init"]["max_abs_delta"],
                        "rms_delta": row["live_student_parameter_delta_from_E05_init"]["rms_delta_all_named_parameter_elements"],
                        "optimizer_step_values": row["optimizer"]["step_values"]} for variant, row in groups.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
