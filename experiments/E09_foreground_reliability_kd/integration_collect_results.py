"""Collect already archived E09 integration evidence; no model or dataset loading."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs/integration_20261027T075437Z"
DIAG = HERE / "runs/failure_diagnostics_20261027T081514Z"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def empty_stats():
    return {"count": 0, "mean": None, "median": None, "p5": None,
            "p95": None, "min": None, "max": None}


def main():
    original = read(RUN / "integration_results.json")
    result = deepcopy(original)
    result.update(schema_version=2, status="failed", readiness="NOT READY",
        collected_utc=datetime.now(timezone.utc).isoformat(),
        safe_to_start_formal_A0_A4=False,
        principal_blocker="All variants abort on first real augmented Train forward: dense teacher reg_max=1 decoding contains reversed xyxy; no backward/step.",
        formal_training_started=False, val_test_metrics_run=False,
        full_resume_supported=False, formula_or_core_changed=False,
        failed_runs_immutable=True,
        original_attempt_results=str((RUN / "integration_results.json").relative_to(HERE)))
    result["variants"] = {}
    initial = []
    metric_names = ("Z", "Q", "rho", "GT_coverage_M_sum", "effective_foreground_positions",
                    "KD_loss", "detection_loss", "KD_gradient_norm", "detection_gradient_norm")
    for variant in ("A2", "A3", "A4"):
        run = RUN / variant
        progress = read(run / "progress.json")
        assert progress["successful_updates"] == progress["backwards"] == progress["optimizer_attempts"] == 0
        failure = read(run / "failure.json")
        assert "teacher decoding produced reversed xyxy boxes" in failure["traceback"]
        initialization = read(run / "initialization.json")
        initial.append(initialization)
        result["variants"][variant] = {
            "status": "failed_first_real_forward", "target_successful_updates": 10,
            "attempted_real_forward_calls": 1, "completed_forward_backward_microbatches": 0,
            "raw_progress": progress, "backward_calls": 0, "optimizer_attempts": 0,
            "successful_optimizer_updates": 0, "amp_overflow_skip_calls": 0,
            "zero_skip_interpretation": "No optimizer attempt; this is not successful AMP training.",
            "initial_state_sha256": initialization,
            "amp_preflight": read(run / "amp_preflight.json"),
            "effective_optimizer": read(run / "effective_optimizer.json"),
            "training_batch_records": [], "training_optimizer_records": [],
            "training_statistics_status": "unmeasured: aborted before any per-level KD loss or backward",
            "training_level_statistics": {f"P{level}": {name: empty_stats() for name in metric_names}
                                          for level in (3, 4, 5)},
            "empty_GT_completed_batches": 0,
            "empty_GT_interpretation": "No complete observed batch; negative-only loss/gradient probe was not reached.",
            "nonfinite_loss_or_gradient_incidence": {"observed_completed_batches": 0, "count": None,
                "reason": "No full loss/gradient observation; geometric ValueError is not NaN/Inf or GradScaler overflow."},
            "teacher_gradient_check": "not_reached", "student_gradient_check": "not_reached",
            "projector_gradient_check": "not_reached", "teacher_live_state_after_run": "not_persisted",
            "EMA_update_check": "not_reached", "checkpoint_save_check": "not_reached",
            "ordinary_student_export_check": "not_reached", "eval_KD_disabled_probe": "not_reached",
            "performance": {"training_peak_allocated_bytes": None, "training_peak_reserved_bytes": None,
                "successful_step_ms": empty_stats(), "full_quality_ms": empty_stats(),
                "loader_bottleneck_measured": False, "memory_growth_measured": False},
            "failure": failure, "evidence_directory": str(run.relative_to(HERE))}
    assert initial[0] == initial[1] == initial[2]
    result["comparability"] = {
        "initial_student_teacher_projector_state_identical": True,
        "same_explicit_config_seed_and_subset": True,
        "augmented_tensor_hash_cross_variant_match_verified": False,
        "reason": "A2 did not return a successful result; reference remains None and per-micro hashes were not persisted before failure.",
        "A3_A4_effective_mass": {"source_and_algebra_audited": True, "real_training_check_completed": False,
            "formula": "A3 mass=Q/(Z+delta); A4 mass=(Q/Z)*Z/(Z+delta) for Z>0; differentiable zero otherwise.",
            "q_in_A3_denominator": False, "delta_in_rho_denominator": False}}
    manifest = read(HERE / "train_subset_manifest.json")
    result["subset"] = {"manifest": "train_subset_manifest.json", "manifest_sha256": sha(HERE / "train_subset_manifest.json"),
        "counts": manifest["counts"], "usage": "Train only", "data_yaml": "dataset.train-only.yaml",
        "physical_copy": True, "original_Val_Test_images_labels_opened": False,
        "cache": "integration_data/labels/train.cache",
        "native_val_loader": "same isolated Train64 setup placeholder; no validator called",
        "historical_path_relocation": manifest["path_relocation"]}
    diagnostic = read(DIAG / "failure_diagnostics.json")
    subgroup = read(DIAG / "subgroup_diagnostics.json")
    modes = {}
    for mode, data in diagnostic["modes"].items():
        levels = []
        for level in data["levels"]:
            supported_invalid = level["batch_counts"]["invalid_GT_supported_positions"]
            assert supported_invalid == 0
            Z, Q = level["batch_Z"], level["batch_known_valid_Q"]
            levels.append({"level": level["level"], "counts": level["batch_counts"],
                "Msum": sum(row["Msum"] for row in level["images"]),
                "diagnostic_Z": Z, "diagnostic_known_valid_Q": Q,
                "diagnostic_analytical_foreground_rho": Q / Z if Z > 0 else None,
                "analytical_rho_reason": "All GT-supported teacher boxes are valid in this reconstruction; outside-support reversal still aborts actual model loss.",
                "actual_executed_training_rho": None,
                "supported_q_position_statistics": level["batch_valid_supported_q"],
                "images": [{**row, "actual_rho_reason_clarification":
                    "Actual loss aborted at a dense background reversal before foreground q; all GT-supported boxes are valid in this reconstructed batch. Original generic reason text is retained from the diagnostic."
                    } for row in level["images"]]})
        modes[mode] = {key: value for key, value in data.items() if key != "levels"}
        modes[mode]["levels"] = levels
        modes[mode]["size_and_presence"] = {
            key: subgroup["modes"][mode][key] for key in ("size_groups", "presence_groups", "overall_object_and_support_summaries")}
    result["independent_teacher_failure_diagnostic"] = {
        "evidence": str((DIAG / "failure_diagnostics.json").relative_to(HERE)),
        "subgroup_evidence": str((DIAG / "subgroup_diagnostics.json").relative_to(HERE)),
        "scope": diagnostic["scope"], "reconstruction": diagnostic["reconstruction"],
        "input": diagnostic["input"], "no_optimization": diagnostic["no_optimization"],
        "teacher_state_unchanged": diagnostic["teacher_state_unchanged"],
        "modes": modes, "strict_decode_cpu_scalar_profile": diagnostic["strict_decode_cpu_scalar_profile"],
        "not_training_statistics": True, "actual_training_losses_or_gradients_computed": False,
        "diagnostic_artifacts": [str(p.relative_to(HERE)) for p in sorted(DIAG.iterdir()) if p.is_file()]}
    guard = read(HERE / "integration_guard_after.json")
    result["protection"] = {"evidence": "integration_guard_after.json", "sha256": sha(HERE / "integration_guard_after.json"),
        "ok": guard["ok"], "hard_scope": guard["hard_protection_conclusion_scope"],
        "protected_content": guard["protected_content"],
        "original_data_stat_inventory": guard["original_data_stat_inventory"],
        "train_subset": guard["train_subset"], "cache_check": guard["cache_check"],
        "unsnapshotted_existing_pyc_count": guard["not_covered_existing_cache_evidence"]["count"]}
    result["attempt_history"] = [{"directory": f"runs/integration_{stamp}", "stage": stage, "successful_updates": 0}
        for stamp, stage in (("20261027T074930Z", "custom dense AMP threshold failure"),
                             ("20261027T075145Z", "explicit many branch; same custom dense AMP threshold failure"),
                             ("20261027T075437Z", "local postNMS AMP gate passed; strict geometry failure on real augmented batch"))]
    result["diagnostic_instrumentation_failure"] = {
        "directory": "runs/failure_diagnostics_20261027T081434Z",
        "reason": "Hash helper attempted numpy() on augmented GT moved to CUDA by preprocess_batch.",
        "fix": "Only new diagnostic hash serialization changed to CPU; archived failed source/log; core and formula unchanged.",
        "optimization_calls": 0}
    result["lifecycle"] = {
        "ordinary_student_saved_after_training": False, "wrapped_training_checkpoint_saved_after_training": False,
        "full_optimizer_GradScaler_EMA_RNG_progress_resume_supported": False,
        "reconstructed_batch_pt_is_model_checkpoint": False,
        "resume_fail_closed_protection_preserved": True}
    result["unresolved_items"] = [
        "Teacher invalid finite geometry policy and real-batch regression test before any optimization retry",
        "Real backward/10 successful updates per variant/finite teacher-student-projector gradient and state checks",
        "Training per-batch rho/size/high-score-low-IoU and A3/A4 mass/loss/gradient statistics",
        "Negative-only actual loss/backward probe, EMA/update/eval-KD-disabled/checkpoint/ordinary export",
        "Full FR-specific resume implementation and interrupted-vs-continuous restoration test",
        "Pre-forward batch evidence and cross-variant hash persistence; failed-run nonzero exit status",
        "RTX4060 training memory/step latency/quality/synchronization/loader profiling",
        "Frozen A0/A1 and A2-A4 formal fixed-budget configuration/evaluation protocol"]
    artifacts = [HERE / name for name in ("INTEGRATION_REPORT.md", "FORMAL_EXPERIMENT_READINESS.md",
        "integration_config.yaml", "train_subset_manifest.json", "dataset.train-only.yaml",
        "integration_guard_before.json", "integration_guard_after.json", "integration_source_audit.md",
        "integration_failure_review.md")]
    artifacts += sorted(HERE.glob("integration_*.py"))
    artifacts += [DIAG / "failure_diagnostics.json", DIAG / "subgroup_diagnostics.json"]
    result["final_artifact_sha256"] = {str(path.relative_to(HERE)): sha(path) for path in artifacts}
    (HERE / "integration_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "readiness": result["readiness"],
        "updates": {v: r["successful_optimizer_updates"] for v, r in result["variants"].items()},
        "protection_ok": guard["ok"]}))


if __name__ == "__main__":
    main()
