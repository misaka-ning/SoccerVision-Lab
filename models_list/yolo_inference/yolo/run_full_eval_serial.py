"""Resumable conservative full-test evaluation over CanMV's USB serial link.

The host keeps the authoritative checkpoint. Each batch first caches the
dataset images as 384x288 JPEGs, uploads at most 16 resized JPGs to
``/sdcard/batch_images``, runs ``canmv_batch_infer.py``, downloads compact
JSON/packed-mask records, then removes the batch from the board. Original
dataset images are never modified.

This driver is intentionally not started automatically: a full run over the
current serial link is expected to take hours. Start it with the project
environment and ``--resume`` after confirming the board is connected.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SERIAL = "/dev/ttyACM0"
REMOTE_ROOT = "/sdcard"
REMOTE_IMAGES = REMOTE_ROOT + "/batch_images"
REMOTE_RESULTS = REMOTE_ROOT + "/batch_results"
REMOTE_MANIFEST = REMOTE_ROOT + "/batch_manifest.txt"
REMOTE_KMODEL = REMOTE_ROOT + "/yolo11_multitask_384x288_uint8_nchw.kmodel"
LOCAL_KMODEL = ROOT / "runs/optimized/yolo11_multitask_384x288_uint8_nchw.kmodel"
CANMV_SCRIPT = ROOT / "yolo/canmv_batch_infer.py"
OUT = ROOT / "runs/full_eval_serial"
STATE_PATH = OUT / "state.json"
BATCH_SIZE = 16
MODEL_W, MODEL_H = 384, 288
RESIZED_DIR = OUT / "resized_inputs"


def run_mpremote(*args: str, timeout: int = 180) -> None:
    command = ["/home/sunteng/.local/bin/mpremote", "connect", SERIAL, *args]
    env = dict(os.environ)
    env.pop("PYTHONNOUSERSITE", None)
    subprocess.run(command, check=True, timeout=timeout, env=env)


def run_upload(local: Path, remote: str) -> None:
    env = dict(os.environ)
    env.pop("PYTHONNOUSERSITE", None)
    subprocess.run(["python3", "/tmp/upload_kmodel_segments.py", str(local), remote], check=True, timeout=900, env=env)


def prepare_upload_image(local: Path, rel: str) -> Path:
    """Create/cache the exact model-size JPEG sent to K230.

    The original dataset image is never modified.  Direct bilinear resize
    matches the PC preprocessing used by the optimized 384x288 ONNX model.
    """
    cache = RESIZED_DIR / rel.replace("/", "__")
    cache = cache.with_suffix(".jpg")
    if not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(local) as image:
            image.convert("RGB").resize((MODEL_W, MODEL_H), Image.Resampling.BILINEAR).save(cache, quality=95, subsampling=0)
    return cache


def retry_upload(local: Path, remote: str, *, attempts: int = 5) -> None:
    last = None
    for attempt in range(1, attempts + 1):
        try:
            run_upload(local, remote)
            return
        except Exception as exc:
            last = exc
            print(f"upload retry {attempt}/{attempts}: {local.name}: {exc}", flush=True)
            time.sleep(min(10, attempt * 2))
    raise RuntimeError(f"upload failed after {attempts} attempts: {local}") from last


def retry_mpremote(*args: str, timeout: int = 180, attempts: int = 4) -> None:
    last = None
    for attempt in range(1, attempts + 1):
        try:
            run_mpremote(*args, timeout=timeout)
            return
        except Exception as exc:
            last = exc
            print(f"mpremote retry {attempt}/{attempts}: {args[0] if args else ''}: {exc}", flush=True)
            time.sleep(min(10, attempt * 2))
    raise RuntimeError(f"mpremote command failed after {attempts} attempts: {args}") from last


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files() -> list[tuple[str, Path, Path, Path | None]]:
    items: list[tuple[str, Path, Path, Path | None]] = []
    lack = ROOT / "data/torso21_combined/test/lack-of-robot"
    for p in sorted(lack.glob("*.jpg")):
        items.append(("lack-of-robot/" + p.name, p, lack / "_annotations.coco.json", lack / "line_masks" / (p.stem + ".png")))
    robot = ROOT / "data/torso21_combined/test/robot-only/test"
    for p in sorted(robot.glob("*.jpg")):
        items.append(("robot-only/test/" + p.name, p, robot / "_annotations.coco.json", None))
    return items


def ensure_remote_dirs() -> None:
    run_mpremote("exec", "import os; e=[x[0] for x in os.ilistdir('/sdcard')]; [os.mkdir(p) for p,n in (('/sdcard/batch_images','batch_images'),('/sdcard/batch_results','batch_results')) if n not in e]")


def clear_remote_batch() -> None:
    code = "import os\nfor d in ('/sdcard/batch_images','/sdcard/batch_results'):\n for x in os.ilistdir(d):\n  try: os.remove(d+'/'+x[0])\n  except: pass"
    run_mpremote("exec", code)


def save_state(state: dict) -> None:
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE_PATH)


def progress_state(state: dict, **updates) -> None:
    state.update(updates)
    save_state(state)


def load_state(items: list[tuple[str, Path, Path, Path | None]]) -> dict:
    if STATE_PATH.is_file():
        state = json.loads(STATE_PATH.read_text())
        if state.get("total") == len(items):
            return state
    return {"total": len(items), "completed": [], "started_at": time.time(), "batch_size": BATCH_SIZE}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="resume from runs/full_eval_serial/state.json")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    if not LOCAL_KMODEL.is_file() or not CANMV_SCRIPT.is_file():
        raise FileNotFoundError("optimized KModel or CanMV batch script is missing")
    if not args.resume and OUT.exists():
        raise RuntimeError(f"{OUT} exists; use --resume to continue safely")
    OUT.mkdir(parents=True, exist_ok=True)
    items = collect_files()
    state = load_state(items) if args.resume else {"total": len(items), "completed": [], "started_at": time.time(), "batch_size": args.batch_size}
    done = set(state["completed"])
    ensure_remote_dirs()

    # Establish a fresh rate baseline for this invocation. The historical
    # ``started_at`` may include overnight pauses or previous failed runs.
    state["run_started_at"] = time.time()
    state["run_started_completed"] = len(done)
    state["error"] = ""
    progress_state(state, phase="starting", current_file="")

    # Verify the model once; its SHA is recorded in the checkpoint.
    state["kmodel_sha256"] = sha256(LOCAL_KMODEL)
    state["kmodel"] = str(LOCAL_KMODEL)
    save_state(state)

    for batch_start in range(0, len(items), args.batch_size):
        batch = [x for x in items[batch_start:batch_start + args.batch_size] if x[0] not in done]
        if not batch:
            continue
        batch_id = batch_start // args.batch_size
        print(f"BATCH {batch_id}: {len(batch)} images", flush=True)
        progress_state(state, active_batch=batch_id, batch_total=len(batch), batch_completed=0, phase="clearing", current_file="")
        retry_mpremote("exec", "import os\nfor d in ('/sdcard/batch_images','/sdcard/batch_results'):\n for x in os.ilistdir(d):\n  try: os.remove(d+'/'+x[0])\n  except: pass", timeout=180)
        manifest = OUT / f"batch_{batch_id:04d}.manifest"
        manifest.write_text("\n".join(p.name for _, p, _, _ in batch) + "\n")
        for index, (rel, local, _ann, _mask) in enumerate(batch, 1):
            progress_state(state, phase="uploading", current_file=rel, batch_completed=index - 1)
            upload_image = prepare_upload_image(local, rel)
            retry_upload(upload_image, REMOTE_IMAGES + "/" + local.name)
        progress_state(state, phase="uploading manifest", current_file="", batch_completed=len(batch))
        retry_mpremote("fs", "cp", str(manifest), ":" + REMOTE_MANIFEST, timeout=60)
        retry_mpremote("fs", "cp", str(CANMV_SCRIPT), ":/sdcard/canmv_batch_infer.py", timeout=60)
        progress_state(state, phase="K230 inference", current_file="")
        retry_mpremote("exec", "g={'__name__':'__main__','IMAGE_DIR':'/sdcard/batch_images','MANIFEST':'/sdcard/batch_manifest.txt','RESULT_DIR':'/sdcard/batch_results','KMODEL':'/sdcard/yolo11_multitask_384x288_uint8_nchw.kmodel'}; exec(open('/sdcard/canmv_batch_infer.py').read(),g)", timeout=1800, attempts=3)
        local_batch = OUT / f"batch_{batch_id:04d}"
        local_batch.mkdir(exist_ok=True)
        for index, (_rel, local, _ann, _mask) in enumerate(batch, 1):
            stem = local.stem
            progress_state(state, phase="downloading results", current_file=_rel, batch_completed=index - 1)
            retry_mpremote("fs", "cp", ":" + REMOTE_RESULTS + "/" + stem + ".json", str(local_batch / (stem + ".json")), timeout=180)
            retry_mpremote("fs", "cp", ":" + REMOTE_RESULTS + "/" + stem + ".mask", str(local_batch / (stem + ".mask")), timeout=180)
        # Only mark a batch complete after every result file reached the host.
        for rel, local, _ann, _mask in batch:
            if not (local_batch / (local.stem + ".json")).is_file() or not (local_batch / (local.stem + ".mask")).is_file():
                raise RuntimeError(f"missing result for {rel}")
            done.add(rel)
        state["completed"] = sorted(done)
        state["last_batch"] = batch_id
        state["active_batch"] = batch_id
        state["batch_completed"] = len(batch)
        state["phase"] = "checkpointing"
        state["current_file"] = ""
        save_state(state)
        retry_mpremote("exec", "import os\nfor d in ('/sdcard/batch_images','/sdcard/batch_results'):\n for x in os.ilistdir(d):\n  try: os.remove(d+'/'+x[0])\n  except: pass", timeout=180)
        progress_state(state, phase="idle", current_file="")
        print(f"CHECKPOINT {len(done)}/{len(items)}", flush=True)

    print(f"ALL BATCHES COMPLETE: {len(done)}/{len(items)}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        # Keep the monitor truthful even when a subprocess/serial failure
        # terminates the driver before a batch checkpoint can be committed.
        try:
            OUT.mkdir(parents=True, exist_ok=True)
            state = json.loads(STATE_PATH.read_text()) if STATE_PATH.is_file() else {}
            state.update({"phase": "error", "error": repr(exc), "error_time": time.time()})
            save_state(state)
        except Exception:
            pass
        raise
