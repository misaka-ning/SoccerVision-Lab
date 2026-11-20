"""Fail closed on changes to the locally audited Ultralytics interfaces."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

CONTRACT = Path(__file__).resolve().parents[1] / "ultralytics_contract.json"


def verify_library_contract() -> dict:
    import ultralytics

    expected = json.loads(CONTRACT.read_text(encoding="utf-8"))
    if ultralytics.__version__ != expected["version"]:
        raise RuntimeError(f"FR-KD requires Ultralytics {expected['version']}; found {ultralytics.__version__}")
    actual = {}
    for name, digest in expected["modules"].items():
        module = importlib.import_module(name)
        path = Path(module.__file__)
        actual[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual[name] != digest:
            raise RuntimeError(f"Audited Ultralytics interface changed: {name}; do not silently upgrade")
    return {"version": ultralytics.__version__, "modules": actual}

