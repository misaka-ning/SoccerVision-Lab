"""Final read-only protection audit for the geometry-contract revision.

Execution is intentionally explicit (``--verify``). It never reads original
Val/Test image or label content, rewrites old records, or changes protected
files. The two new reports stay beside this revision's protection_before.json.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any


REVISION = Path(__file__).resolve().parent
E09 = REVISION.parents[1]
PROJECT = E09.parents[1]
ALLOWED_OLD_EDITS = {
    "frkd/functional.py", "frkd/model.py", "integration_diagnostics.py",
    "integration_run.py", "tests/test_functional.py", "tests/test_model.py",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metadata(path: Path) -> dict[str, Any]:
    """Current filesystem evidence; never claim unsaved before inode identity."""
    status = path.stat()
    link_status = path.lstat()
    return {
        "size": status.st_size, "mtime_ns": status.st_mtime_ns,
        "ctime_ns": status.st_ctime_ns, "device": status.st_dev,
        "inode": status.st_ino, "nlink": status.st_nlink,
        "is_symlink": path.is_symlink(), "lstat_inode": link_status.st_ino,
        "lstat_mtime_ns": link_status.st_mtime_ns,
        "symlink_target": str(path.readlink()) if path.is_symlink() else None,
    }


def is_original_holdout_media_or_label(path: Path) -> bool:
    if not path.is_relative_to(PROJECT / "datasets"):
        return False
    parts = path.relative_to(PROJECT / "datasets").parts
    return ("images" in parts or "labels" in parts) and ("val" in parts or "test" in parts)


def verify(suffix: str = "") -> dict[str, Any]:
    started = time.perf_counter()
    before_path = REVISION / "protection_before.json"
    if suffix and (not suffix.isalnum()):
        raise ValueError("Audit suffix must contain only letters/numbers")
    tag = "_" + suffix if suffix else ""
    after_path = REVISION / f"protection_after{tag}.json"
    manifest_path = REVISION / f"change_manifest{tag}.json"
    if after_path.exists() or manifest_path.exists():
        raise FileExistsError("Final revision audit reports already exist; old reports are never overwritten")
    before = json.loads(before_path.read_text(encoding="utf-8"))
    expected_external = before["external_sha256"]
    expected_e09 = before["e09_sha256"]
    expected_data = before["data_stat"]
    external_modified, external_missing, prohibited_requests = [], [], []
    external_current_symlinks = []
    for name, expected in expected_external.items():
        path = Path(name)
        if is_original_holdout_media_or_label(path):
            prohibited_requests.append(name)
            continue
        if not path.is_file():
            external_missing.append(name)
            continue
        actual = sha256(path)
        if actual != expected:
            external_modified.append({"path": name, "before_sha256": expected, "after_sha256": actual})
        if path.is_symlink():
            external_current_symlinks.append({"path": name, **metadata(path)})

    # Stat-only traversal explicitly includes holdout paths, but never opens
    # their image or annotation content. Compare this revision's 39928-item
    # baseline, not a preceding run's inventory.
    current_data = {}
    data_current_symlinks = []
    for path in (PROJECT / "datasets").rglob("*"):
        if path.is_file():
            stat = path.stat()
            current_data[str(path)] = [stat.st_size, stat.st_mtime_ns]
            if path.is_symlink():
                data_current_symlinks.append({"path": str(path), **metadata(path)})
    previous_names, current_names = set(expected_data), set(current_data)
    data_added = sorted(current_names - previous_names)
    data_missing = sorted(previous_names - current_names)
    data_modified = [{"path": name, "before_size_mtime_ns": expected_data[name],
                      "after_size_mtime_ns": current_data[name]}
                     for name in sorted(previous_names & current_names)
                     if expected_data[name] != current_data[name]]

    existing_unchanged = []
    allowed_modified, unauthorized_modified, e09_missing = [], [], []
    for relative, expected in expected_e09.items():
        path = E09 / relative
        if not path.is_file():
            e09_missing.append(relative)
            continue
        actual = sha256(path)
        if actual == expected:
            existing_unchanged.append(relative)
        else:
            entry = {"path": relative, "before_sha256": expected,
                     "after_sha256": actual, **metadata(path)}
            (allowed_modified if relative in ALLOWED_OLD_EDITS else unauthorized_modified).append(entry)

    # Verify all preserved pre-edit source/report/config backups against the
    # immutable pre-run E09 hashes, even for sources allowed to change live.
    backup_entries, backup_failures = [], []
    for path in sorted((REVISION / "before").rglob("*")):
        if not path.is_file():
            continue
        relative = str(path.relative_to(REVISION / "before"))
        expected = expected_e09.get(relative)
        actual = sha256(path)
        entry = {"path": str(path.relative_to(E09)), "original_e09_path": relative,
                 "before_sha256": expected, "backup_sha256": actual,
                 "matches_original_before": expected is not None and actual == expected,
                 **metadata(path)}
        backup_entries.append(entry)
        if not entry["matches_original_before"] or entry["is_symlink"]:
            backup_failures.append(entry)

    subset_manifest = E09 / "train_subset_manifest.json"
    subset = json.loads(subset_manifest.read_text(encoding="utf-8"))
    subset_entries, subset_failures = [], []
    for entry in subset["entries"]:
        for kind in ("image", "label"):
            source = PROJECT / entry[f"source_{kind}_relative"]
            copy = E09 / entry[f"isolated_{kind}_relative"]
            category = "images" if kind == "image" else "labels"
            if entry["usage"] != "train" or source.parent != PROJECT / "datasets" / "v1" / category / "train":
                subset_failures.append({"path": str(source), "error": "Not strictly original v1 Train source"})
                continue
            if not source.is_file() or not copy.is_file():
                subset_failures.append({"path": str(copy), "error": "Missing source/copy"})
                continue
            source_stat, copy_stat = metadata(source), metadata(copy)
            expected = entry[f"{kind}_sha256"]
            source_sha, copy_sha = sha256(source), sha256(copy)
            source_baseline_stat = expected_data.get(str(source))
            source_mtime_unchanged = source_baseline_stat == [source_stat["size"], source_stat["mtime_ns"]]
            copy_independent = (not source_stat["is_symlink"] and not copy_stat["is_symlink"]
                                and copy_stat["nlink"] == 1
                                and (source_stat["device"], source_stat["inode"])
                                != (copy_stat["device"], copy_stat["inode"]))
            result = {"kind": kind, "source_path": str(source.relative_to(PROJECT)),
                      "copy_path": str(copy.relative_to(E09)), "expected_sha256": expected,
                      "source_sha256": source_sha, "copy_sha256": copy_sha,
                      "source_matches_before_size_mtime": source_mtime_unchanged,
                      "copy_is_independent_physical_file": copy_independent,
                      "source_metadata": source_stat, "copy_metadata": copy_stat}
            subset_entries.append(result)
            if not (source_sha == expected == copy_sha and source_mtime_unchanged and copy_independent):
                subset_failures.append(result)

    # Current additions are permitted only within E09. Reports exclude their
    # own two output paths to avoid an impossible self-referential SHA.
    self_outputs = {after_path, manifest_path}
    new_entries = []
    for path in sorted(E09.rglob("*")):
        if not path.is_file() or path in self_outputs:
            continue
        relative = str(path.relative_to(E09))
        if relative in expected_e09:
            continue
        new_entries.append({"path": relative, "sha256": sha256(path), **metadata(path)})
    original_cache_paths = sorted(name for name in current_data
                                  if Path(name).suffix.lower() in (".cache", ".npy"))
    added_original_cache_paths = sorted(set(original_cache_paths) - set(expected_data))
    current_e09_caches = sorted(str(path.relative_to(E09)) for path in E09.rglob("*")
                                if path.is_file() and path.suffix.lower() in (".cache", ".npy"))
    new_symlinks = [entry for entry in new_entries if entry["is_symlink"]]
    ok = not (external_modified or external_missing or prohibited_requests or data_added or data_missing
              or data_modified or unauthorized_modified or e09_missing or backup_failures
              or subset_failures or new_symlinks)
    change_manifest = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "revision": str(REVISION.relative_to(E09)),
        "protection_before_sha256": sha256(before_path),
        "allowed_existing_file_edits": sorted(ALLOWED_OLD_EDITS),
        "allowed_existing_modified": allowed_modified,
        "unauthorized_existing_modified": unauthorized_modified,
        "existing_unchanged_count": len(existing_unchanged),
        "existing_missing": e09_missing,
        "new_files": new_entries, "new_file_count": len(new_entries),
        "new_suffix_counts": dict(Counter(Path(entry["path"]).suffix for entry in new_entries)),
        "excluded_self_outputs": [str(path.relative_to(E09)) for path in sorted(self_outputs)],
        "scope": "E09 additions allowed; old artifacts unchanged unless one of the six explicitly allowed source/test files",
    }
    result = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "ok": ok,
        "elapsed_seconds": time.perf_counter() - started,
        "protection_before_sha256": sha256(before_path), "verification_script_sha256": sha256(Path(__file__)),
        "external_protection": {"expected_files": len(expected_external),
                                "checked_files": len(expected_external) - len(external_missing) - len(prohibited_requests),
                                "modified": external_modified, "missing": external_missing,
                                "prohibited_original_holdout_content_requests": prohibited_requests,
                                "current_symlinks": external_current_symlinks},
        "original_data_stat": {"before_files": len(expected_data), "after_files": len(current_data),
                               "added": data_added, "missing": data_missing, "size_or_mtime_changed": data_modified,
                               "current_symlinks": data_current_symlinks,
                               "scope": "This revision's snapshot; original Val/Test images/labels receive stat-only inspection"},
        "old_e09_protection": {"before_files": len(expected_e09), "unchanged_files": len(existing_unchanged),
                               "allowed_modified": allowed_modified, "unauthorized_modified": unauthorized_modified,
                               "missing": e09_missing,
                               "all_old_runs_root_failure_json_configs_readonly_weights_reports_protected": not unauthorized_modified and not e09_missing},
        "preserved_before_backups": {"files": len(backup_entries), "entries": backup_entries, "failures": backup_failures},
        "train_subset": {"manifest_sha256": sha256(subset_manifest), "images": len(subset["entries"]),
                         "source_copy_file_pairs_checked": len(subset_entries), "entries": subset_entries,
                         "failures": subset_failures,
                         "metadata_limits": "Source size/mtime is compared with this revision's data_stat. Current source/copy inode, nlink, symlink and mtime are recorded. Before snapshot contains no inode/ctime or isolated-copy mtime, so historical inode/ctime/copy-mtime identity is not claimed."},
        "cache_check": {"original_data_current_caches": original_cache_paths,
                        "original_data_added_caches": added_original_cache_paths,
                        "current_e09_caches": current_e09_caches,
                        "new_native_data_cache_confined_to_e09": not added_original_cache_paths},
        "additions": {"new_e09_files": len(new_entries), "new_symlinks": new_symlinks,
                      "all_new_files_have_sha256_in_change_manifest": True},
        "no_original_Val_Test_image_label_content_read": True,
        "hard_protection_scope": "Selected external/old-E09 content hashes and original-data size/mtime inventory, plus current Train64 physical-copy integrity; do not infer historical inode/unsnapshotted byte protection.",
    }
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(change_manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    result["change_manifest_sha256"] = sha256(manifest_path)
    with after_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Run final audit only after the controlled retest is complete")
    parser.add_argument("--suffix", default="", help="Create a new named audit without overwriting any earlier report")
    arguments = parser.parse_args()
    if not arguments.verify:
        parser.error("Use --verify only after the root agent authorizes final verification")
    result = verify(arguments.suffix)
    print(json.dumps({"ok": result["ok"],
                      "external_files": result["external_protection"]["checked_files"],
                      "original_data_before": result["original_data_stat"]["before_files"],
                      "original_data_after": result["original_data_stat"]["after_files"],
                      "old_e09_files": result["old_e09_protection"]["before_files"],
                      "allowed_old_modifications": len(result["old_e09_protection"]["allowed_modified"]),
                      "old_unauthorized_modifications": len(result["old_e09_protection"]["unauthorized_modified"]),
                      "new_e09_files": result["additions"]["new_e09_files"],
                      "subset_failures": len(result["train_subset"]["failures"]),
                      "after_path": str(REVISION / ("protection_after"+("_"+arguments.suffix if arguments.suffix else "")+".json")),
                      "change_manifest": str(REVISION / ("change_manifest"+("_"+arguments.suffix if arguments.suffix else "")+".json"))}, ensure_ascii=False, indent=2))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
