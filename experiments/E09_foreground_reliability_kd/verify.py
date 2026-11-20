#!/usr/bin/env python3
"""Run engineering tests only. This file has no training or dataset entry point."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class RecordedResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed_ids = []

    def addSuccess(self, test):
        self.passed_ids.append(test.id())
        super().addSuccess(test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "verification.json")
    parser.add_argument("--protected-before", type=Path,
                        help="Optional read-only SHA/metadata snapshot for this implementation session")
    args = parser.parse_args()
    import torch
    from frkd.contract import CONTRACT, verify_library_contract

    contract = verify_library_contract()
    started = time.monotonic()
    suite = unittest.defaultTestLoader.discover(str(HERE / "tests"), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2, resultclass=RecordedResult).run(suite)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Synthetic engineering verification only; no formal training or detection metrics",
        "runtime": {"python": sys.version.split()[0], "torch": torch.__version__,
                    "ultralytics": contract["version"], "cuda_available": torch.cuda.is_available(),
                    "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "tests": {"run": result.testsRun, "passed": len(result.passed_ids),
                  "failures": len(result.failures), "errors": len(result.errors),
                  "skipped": [{"test": t.id(), "reason": reason} for t, reason in result.skipped],
                  "passed_ids": result.passed_ids, "successful": result.wasSuccessful(),
                  "elapsed_seconds": time.monotonic() - started},
        "library_contract": verify_library_contract(),
        "specification_sha256": json.loads(CONTRACT.read_text())["specifications"],
        "test_data": "Synthetic tensors/images and random architecture initialization; no dataset loader",
        "formal_training_started": False,
    }
    integrity_ok = True
    if args.protected_before:
        snapshot = json.loads(args.protected_before.read_text())
        changed = []
        for name, expected in snapshot["sha256"].items():
            path = Path(name)
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                changed.append(name)
        old_metadata = snapshot["data_stat"]
        actual = {}
        root = HERE.parents[1]
        for name in ("datasets", "dataset_versions"):
            directory = root / name
            if directory.exists():
                for path in directory.rglob("*"):
                    if path.is_file():
                        st = path.stat()
                        actual[str(path)] = [st.st_size, st.st_mtime_ns]
        altered = sorted(name for name in set(old_metadata) | set(actual)
                         if old_metadata.get(name) != actual.get(name))
        integrity_ok = not changed and not altered
        report["protected_inputs"] = {
            "content_hash_files": len(snapshot["sha256"]), "changed_content": changed,
            "data_metadata_entries": len(old_metadata), "changed_data_metadata": altered,
            "passed": integrity_ok,
            "limit": "Data-tree check uses size/mtime inventory, not image or Test-label content hashes",
        }
    report["source_sha256"] = {
        str(path.relative_to(HERE)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(HERE.rglob("*.py")) if "__pycache__" not in path.parts
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if result.wasSuccessful() and integrity_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
