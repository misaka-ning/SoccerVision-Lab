"""Read-only post-run verification of the E09 pre-execution protection snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path


E09 = Path(__file__).resolve().parent
PROJECT = E09.parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(replace_generated_report: bool = False) -> None:
    output = E09 / "integration_guard_after.json"
    if output.exists() and not replace_generated_report:
        raise FileExistsError(f"Refusing to overwrite {output}")
    previous_report_sha256 = sha256(output) if output.exists() else None
    started = time.perf_counter()
    before_path = E09 / "integration_guard_before.json"
    before = json.loads(before_path.read_text(encoding="utf-8"))
    expected_hashes = before["sha256"]
    expected_data_stat = before["data_stat"]
    before_epoch_ns = int(datetime.fromisoformat(before["created_utc"]).timestamp() * 1_000_000_000)
    modified, missing, prohibited = [], [], []
    for name, expected in expected_hashes.items():
        path = Path(name)
        # Image/label content in the original Val/Test is never opened, even if
        # a malformed protection input accidentally includes such a path.
        if path.is_relative_to(PROJECT / "datasets"):
            parts = path.relative_to(PROJECT / "datasets").parts
            if ("images" in parts or "labels" in parts) and ("test" in parts or "val" in parts):
                prohibited.append(name)
                continue
        if not path.is_file():
            missing.append(name)
        else:
            actual = sha256(path)
            if actual != expected:
                modified.append({"path": name, "before_sha256": expected, "after_sha256": actual})

    current_data_stat = {}
    for path in (PROJECT / "datasets").rglob("*"):
        if path.is_file():
            stat = path.stat()
            current_data_stat[str(path)] = [stat.st_size, stat.st_mtime_ns]
    old_names, new_names = set(expected_data_stat), set(current_data_stat)
    data_added = sorted(new_names - old_names)
    data_missing = sorted(old_names - new_names)
    data_modified = [{"path": name, "before_size_mtime_ns": expected_data_stat[name],
                      "after_size_mtime_ns": current_data_stat[name]}
                     for name in sorted(old_names & new_names)
                     if expected_data_stat[name] != current_data_stat[name]]

    # The pre-run snapshot's selected-file hash policy omits some .pyc files.
    # Their bytes were never in the snapshot, so present-but-unlisted is not
    # equivalent to newly created. Keep the coverage limitation explicit.
    roots = [PROJECT / "experiments" / name for name in (
        "E01_baseline", "E05_yolo26n", "E06_distillation", "E07_warmstart_distillation")]
    roots += [PROJECT / "models_list", PROJECT / "baseline",
              PROJECT / "docs" / "papers" / "foreground-reliability-kd"]
    inventory_differences = []
    not_covered_cache_evidence = []
    for root in roots:
        expected = {name for name in expected_hashes if Path(name).is_relative_to(root)}
        actual = {str(path) for path in root.rglob("*") if path.is_file()}
        unlisted = sorted(actual - expected)
        pre_snapshot_unlisted = []
        unexpected_unlisted = []
        for name in unlisted:
            path = Path(name)
            stat = path.stat()
            if (path.suffix == ".pyc" and stat.st_ctime_ns < before_epoch_ns
                    and stat.st_mtime_ns < before_epoch_ns):
                pre_snapshot_unlisted.append(name)
                not_covered_cache_evidence.append({
                    "path": name, "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns,
                    "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                    "ctime_utc": datetime.fromtimestamp(stat.st_ctime, timezone.utc).isoformat(),
                    "interpretation": "Metadata predates before snapshot, supporting an existing cache; bytes were not snapshotted and are not claimed unchanged"})
            else:
                unexpected_unlisted.append(name)
        inventory_differences.append({"root": str(root), "before_files": len(expected),
                                      "after_files": len(actual), "present_not_in_sha_snapshot": unlisted,
                                      "pre_snapshot_metadata_uncovered_pyc": pre_snapshot_unlisted,
                                      "unexpected_unlisted_files": unexpected_unlisted,
                                      "missing": sorted(expected - actual)})

    subset_path = E09 / "train_subset_manifest.json"
    subset = json.loads(subset_path.read_text(encoding="utf-8"))
    subset_failures = []
    subset_files = 0
    for entry in subset["entries"]:
        if entry["usage"] != "train":
            subset_failures.append({"filename": entry["filename"], "error": "non-Train usage"})
            continue
        for kind in ("image", "label"):
            source = PROJECT / entry[f"source_{kind}_relative"]
            copy = E09 / entry[f"isolated_{kind}_relative"]
            category = "images" if kind == "image" else "labels"
            if source.parent != PROJECT / "datasets" / "v1" / category / "train":
                subset_failures.append({"path": str(source), "error": "source not strictly v1 Train"})
                continue
            expected = entry[f"{kind}_sha256"]
            if not source.is_file() or not copy.is_file():
                subset_failures.append({"path": str(copy), "error": "missing source or copy"})
                continue
            same_content = sha256(source) == expected == sha256(copy)
            independent = (not source.is_symlink() and not copy.is_symlink()
                           and copy.stat().st_nlink == 1
                           and (source.stat().st_dev, source.stat().st_ino)
                           != (copy.stat().st_dev, copy.stat().st_ino))
            if not same_content or not independent:
                subset_failures.append({"path": str(copy), "same_content": same_content,
                                        "independent_physical_copy": independent})
            subset_files += 1

    source_cache_paths = sorted(name for name in current_data_stat
                                if Path(name).suffix.lower() in (".cache", ".npy"))
    added_source_cache_paths = sorted(set(source_cache_paths) - set(expected_data_stat))
    e09_cache_paths = sorted(str(path.relative_to(E09)) for path in E09.rglob("*")
                             if path.is_file() and path.suffix.lower() in (".cache", ".npy"))
    new_old_root_caches = [name for diff in inventory_differences for name in diff["unexpected_unlisted_files"]
                          if Path(name).suffix.lower() in (".cache", ".npy", ".pyc")]
    ok = not (modified or missing or prohibited or data_added or data_missing or data_modified
              or subset_failures or any(diff["unexpected_unlisted_files"] or diff["missing"] for diff in inventory_differences))
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "before_snapshot": str(before_path), "before_snapshot_sha256": sha256(before_path),
        "verification_script_sha256": sha256(Path(__file__)),
        "ok": ok, "elapsed_seconds": time.perf_counter() - started,
        "hard_protection_conclusion_scope": "All 56903 selected pre-run content hashes and all original datasets stat entries are compared. Un-snapshotted .pyc bytes are outside the hard content-protection conclusion.",
        "previous_generated_report_sha256": previous_report_sha256,
        "report_revision_reason": "An initial directory comparison incorrectly treated files omitted by the SHA inventory as additions; the corrected comparison retains their pre-snapshot metadata as coverage evidence instead." if previous_report_sha256 else None,
        "protected_content": {"expected_files": len(expected_hashes),
                              "checked_files": len(expected_hashes) - len(missing) - len(prohibited),
                              "modified": modified, "missing": missing,
                              "prohibited_media_label_hash_requests": prohibited},
        "original_data_stat_inventory": {
            "root": str(PROJECT / "datasets"), "before_files": len(expected_data_stat),
            "after_files": len(current_data_stat), "added": data_added,
            "missing": data_missing, "modified_size_or_mtime_ns": data_modified,
            "scope": "stat-only for the original data tree; no original Val/Test image or label content opened"},
        "protected_root_inventory_coverage": inventory_differences,
        "not_covered_existing_cache_evidence": {
            "count": len(not_covered_cache_evidence),
            "all_ctime_and_mtime_precede_before_snapshot": True,
            "files": not_covered_cache_evidence,
            "interpretation": "Not classified as additions or byte-verified unchanged. Before snapshot excludes these files; metadata supports their pre-existence."},
        "train_subset": {"manifest_sha256": sha256(subset_path), "images": len(subset["entries"]),
                         "source_copy_file_pairs_checked": subset_files, "failures": subset_failures,
                         "checks": "source and copy SHA match immutable v1 manifest values; copy no symlink, nlink=1, different device/inode pair"},
        "cache_check": {"original_data_cache_paths": source_cache_paths,
                        "new_original_data_cache_paths": added_source_cache_paths,
                        "new_protected_root_cache_paths": new_old_root_caches,
                        "e09_cache_paths_relative": e09_cache_paths,
                        "new_native_data_cache_only_E09": not added_source_cache_paths and not new_old_root_caches,
                        "uncovered_pyc_count_with_pre_snapshot_metadata": len(not_covered_cache_evidence),
                        "scope": "Original datasets stat inventory and selected-file snapshot scopes; E09 additions explicitly allowed. Pre-snapshot .pyc omissions are reported separately, not called new or byte-protected. No claim about un-inventoried directories outside these scopes."},
        "e09_additions_allowed": True,
        "no_original_Val_Test_image_label_content_read": True,
    }
    with output.open("w" if replace_generated_report else "x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"ok": ok, "protected_sha_files": len(expected_hashes),
                      "data_files_before": len(expected_data_stat), "data_files_after": len(current_data_stat),
                      "content_modified": len(modified), "content_missing": len(missing),
                      "data_added": len(data_added), "data_missing": len(data_missing),
                      "data_modified": len(data_modified), "subset_failures": len(subset_failures),
                      "e09_caches": e09_cache_paths, "output": str(output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace-generated-report", action="store_true",
                        help="Replace only this script's E09 report while recording its prior SHA")
    arguments = parser.parse_args()
    main(replace_generated_report=arguments.replace_generated_report)
