"""Build an audited, physical, Train-only v1 view for E09 integration checks.

This module never imports Ultralytics, starts a model, or opens Val/Test media or
labels.  Historical absolute paths are only compared as strings.  Current Train
membership must agree between manifest usage and lists/train.txt before any
Train image or annotation is opened.  Existing outputs are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image


E09 = Path(__file__).resolve().parent
PROJECT = E09.parents[1]
FLAGS = ("Small", "Occluded", "Blurred", "No Ball")
SIZE_BINS = ("<16", "[16,32)", "[32,96)", ">=96")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def d640_bin(diameter: float) -> str:
    """Paper section 5.4 bins, not COCO area categories."""
    return SIZE_BINS[0 if diameter < 16 else 1 if diameter < 32 else 2 if diameter < 96 else 3]


def _train_paths(v1: Path, filename: str) -> tuple[Path, Path]:
    if Path(filename).name != filename:
        raise ValueError(f"Manifest filename is not a basename: {filename!r}")
    image = v1 / "images" / "train" / filename
    label = v1 / "labels" / "train" / f"{Path(filename).stem}.txt"
    for path, allowed in ((image, v1 / "images" / "train"), (label, v1 / "labels" / "train")):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Train source must be an existing regular, non-symlink file: {path}")
        if path.resolve().parent != allowed.resolve():
            raise ValueError(f"Source escaped the current v1 Train directory: {path}")
    return image, label


def _candidate(v1: Path, record: dict[str, Any]) -> dict[str, Any]:
    """Read only explicitly qualified Train image header and Train label."""
    image, label = _train_paths(v1, record["filename"])
    with Image.open(image) as source:
        width, height = source.size
        image_format = source.format
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid Train image dimensions: {image}")
    gain = min(640 / width, 640 / height)
    boxes = []
    for line_no, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        values = [float(value) for value in line.split()]
        if len(values) != 5 or not all(math.isfinite(x) for x in values):
            raise ValueError(f"Malformed Train label {label}:{line_no}")
        cls, cx, cy, bw, bh = values
        if cls != 0 or not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            raise ValueError(f"Out-of-contract single-class Train label {label}:{line_no}")
        w640, h640 = bw * width * gain, bh * height * gain
        diameter = math.sqrt(w640 * h640)
        boxes.append({"class": 0, "normalized_xywh": [cx, cy, bw, bh],
                      "w640": w640, "h640": h640, "d640": diameter,
                      "d640_bin": d640_bin(diameter)})
    if len(boxes) != record["box_count"] or bool(boxes) == bool(record["No Ball"]):
        raise ValueError(f"Train label/manifest box count or negative flag disagrees: {image.name}")
    return {"record": record, "image": image, "label": label, "width": width,
            "height": height, "image_format": image_format, "boxes": boxes}


def prepare_subset(root: Path | None = None, size: int = 64, seed: int = 42) -> dict[str, Any]:
    """Create the audited 64-image view and return the complete saved manifest.

    Only size=64 is supported: the fixed selection quotas are part of this
    integration check.  A new independent output location is required to repeat
    materialization; this function refuses to replace a previous result.
    """
    root = Path(root).resolve() if root is not None else E09
    if root != E09:
        raise ValueError("All integration data output must remain in this E09 directory")
    if size != 64:
        raise ValueError("This frozen integration selection is defined for exactly 64 images")
    view = root / "integration_data"
    manifest_path = root / "train_subset_manifest.json"
    yaml_path = root / "dataset.train-only.yaml"
    for output in (view, manifest_path, yaml_path):
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite existing integration artifact: {output}")

    v1 = PROJECT / "datasets" / "v1"
    source_manifest = v1 / "manifest.json"
    train_list = v1 / "lists" / "train.txt"
    source = json.loads(source_manifest.read_text(encoding="utf-8"))
    records = [record for record in source["records"] if record["usage"] == "train"]
    names = [record["filename"] for record in records]
    listed_paths = [Path(line) for line in train_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(path.parent.name != "train" or path.parent.parent.name != "images" for path in listed_paths):
        raise ValueError("Train list contains a path outside an images/train directory")
    listed_names = [path.name for path in listed_paths]
    if len(set(names)) != len(names) or len(set(listed_names)) != len(listed_names):
        raise ValueError("Duplicate filenames in v1 Train manifest or list")
    if set(names) != set(listed_names):
        raise ValueError("v1 Train list and manifest usage=train membership differ")
    if len({Path(name).stem for name in names}) != len(names):
        raise ValueError("Train stems collide and cannot preserve YOLO label mapping")
    listed_by_name = {path.name: str(path) for path in listed_paths}
    if any(str(record["image"]) != listed_by_name[record["filename"]] for record in records):
        raise ValueError("Manifest historical Train image path differs from train.txt")

    # Labels and image headers are inspected only after Train membership passes.
    candidates = [_candidate(v1, record) for record in records]
    rng = random.Random(seed)
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    rank = {candidate["image"].name: n for n, candidate in enumerate(shuffled)}
    selected: list[tuple[dict[str, Any], str]] = []
    used_names: set[str] = set()
    used_frames: set[str] = set()
    eyes: Counter[str] = Counter()
    strata = [
        ("negative_confirmed", 16, lambda c: not c["boxes"]),
        ("box_d640_lt16", 12, lambda c: any(b["d640"] < 16 for b in c["boxes"])),
        ("box_d640_16_to32", 8, lambda c: any(16 <= b["d640"] < 32 for b in c["boxes"])),
        ("image_level_occluded", 10, lambda c: bool(c["boxes"]) and bool(c["record"]["Occluded"])),
        ("image_level_blurred", 10, lambda c: bool(c["boxes"]) and bool(c["record"]["Blurred"])),
        ("normal_positive", 8, lambda c: bool(c["boxes"]) and not any(c["record"][key] for key in FLAGS[:3])),
    ]
    available_by_stratum = {}
    for reason, quota, predicate in strata:
        available_by_stratum[reason] = sum(bool(predicate(candidate)) for candidate in candidates)
        for _ in range(quota):
            eligible = [candidate for candidate in candidates
                        if candidate["image"].name not in used_names and predicate(candidate)]
            if not eligible:
                raise ValueError(f"Insufficient unused Train examples for {reason}; no Val/Test fallback allowed")
            # Prefer distinct source frame units and balanced known stereo eyes.
            # Unknown eye is retained when it uniquely contributes a stratum.
            candidate = min(eligible, key=lambda c: (
                c["record"]["frame_unit_id"] in used_frames,
                c["record"]["eye"] not in ("left", "right"),
                eyes[c["record"]["eye"]], rank[c["image"].name]))
            selected.append((candidate, reason))
            used_names.add(candidate["image"].name)
            used_frames.add(candidate["record"]["frame_unit_id"])
            eyes[candidate["record"]["eye"]] += 1
    if len(selected) != 64 or not all(eyes[eye] for eye in ("left", "right")):
        raise ValueError("Fixed subset size or known stereo eye coverage failed")
    if not any(len(candidate["boxes"]) > 1 for candidate, _ in selected):
        # Multi-box coverage is an engineering edge case, not an image-level
        # scene flag. Preserve all quotas by replacing within a chosen stratum.
        replacements = [c for c in candidates if len(c["boxes"]) > 1 and c["image"].name not in used_names]
        replaced = False
        for index in range(len(selected) - 1, -1, -1):
            old, reason = selected[index]
            predicate = next(test for key, _, test in strata if key == reason)
            eligible = [c for c in replacements if predicate(c)]
            if eligible:
                chosen = min(eligible, key=lambda c: (c["record"]["frame_unit_id"] in used_frames,
                                                    c["record"]["eye"] != old["record"]["eye"],
                                                    rank[c["image"].name]))
                selected[index] = (chosen, reason + "; multi_box_coverage")
                replaced = True
                break
        if not replaced:
            raise ValueError("Could not cover multi-box Train case while retaining frozen selection quotas")

    # Fail before materialization if any selected current source differs from
    # the immutable SHA recorded by the v1 materialization manifest.
    for candidate, _ in selected:
        record = candidate["record"]
        for key in ("image", "label"):
            actual = sha256(candidate[key])
            if actual != record[f"{key}_sha256"]:
                raise ValueError(f"Selected Train {key} SHA differs from v1 manifest: {candidate[key]}")

    image_dir, label_dir = view / "images" / "train", view / "labels" / "train"
    image_dir.mkdir(parents=True, exist_ok=False)
    label_dir.mkdir(parents=True, exist_ok=False)
    entries = []
    for index, (candidate, reason) in enumerate(selected):
        record = candidate["record"]
        destinations = {"image": image_dir / candidate["image"].name,
                        "label": label_dir / candidate["label"].name}
        for key, destination in destinations.items():
            with candidate[key].open("rb") as source_stream, destination.open("xb") as destination_stream:
                shutil.copyfileobj(source_stream, destination_stream)
            if destination.is_symlink() or destination.stat().st_nlink != 1:
                raise ValueError(f"Isolated view is not an independent physical file: {destination}")
            if destination.stat().st_ino == candidate[key].stat().st_ino:
                raise ValueError(f"Isolated view unexpectedly shares source inode: {destination}")
            if sha256(destination) != record[f"{key}_sha256"] or sha256(candidate[key]) != record[f"{key}_sha256"]:
                raise ValueError(f"SHA changed during physical copy: {destination}")
        entries.append({
            "selection_index": index, "filename": record["filename"], "usage": "train",
            "train_membership": "manifest.usage=train AND lists/train.txt basename and historical path agreement",
            "selection_reason": reason,
            "source_image_relative": str(candidate["image"].relative_to(PROJECT)),
            "source_label_relative": str(candidate["label"].relative_to(PROJECT)),
            "isolated_image_relative": str(destinations["image"].relative_to(root)),
            "isolated_label_relative": str(destinations["label"].relative_to(root)),
            "image_sha256": record["image_sha256"], "label_sha256": record["label_sha256"],
            "v1_historical_image_string": record["image"], "v1_historical_label_string": record["label"],
            "source_sha_matches_v1_manifest": True, "physical_copy_sha_matches": True,
            "original_width": candidate["width"], "original_height": candidate["height"],
            "image_format": candidate["image_format"], "eye": record["eye"],
            "source": record["source"], "source_frame_idx": record["source_frame_idx"],
            "frame_unit_id": record["frame_unit_id"], "session_id": record["session_id"],
            "segment_id": record["segment_id"], "annotation_status": record["annotation_status"],
            "image_level_flags": {flag: bool(record[flag]) for flag in FLAGS},
            "box_count": len(candidate["boxes"]), "boxes": candidate["boxes"],
        })
    counts = {"images": len(entries), "positive_images": sum(bool(e["box_count"]) for e in entries),
              "negative_images": sum(not e["box_count"] for e in entries),
              "boxes": sum(e["box_count"] for e in entries),
              "multi_box_images": sum(e["box_count"] > 1 for e in entries),
              "eyes": dict(Counter(e["eye"] for e in entries)),
              "image_level_flags": {flag: sum(e["image_level_flags"][flag] for e in entries) for flag in FLAGS},
              "per_box_d640_bins": dict(Counter(b["d640_bin"] for e in entries for b in e["boxes"])),
              "source_frame_units": len({e["frame_unit_id"] for e in entries})}
    result = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "E09 real Train short optimization integration acceptance; not accuracy evaluation",
        "seed": seed, "selection_quotas": {reason: quota for reason, quota, _ in strata},
        "eligible_train_strata_counts": available_by_stratum,
        "source_dataset": "datasets/v1", "source_usage": "train",
        "v1_train_count": len(records),
        "source_documents": {str(path.relative_to(PROJECT)): sha256(path) for path in (
            source_manifest, train_list, v1 / "evaluation_protocol.json", v1 / "README.md")},
        "path_relocation": {
            "historical_prefix": "/home/misaka/workspace/dataset_versions/football_holdout_20261019_v1",
            "historical_prefix_exists": (PROJECT / "dataset_versions" / "football_holdout_20261019_v1").exists(),
            "actual_prefix": str(v1),
            "rule": "Explicit usage=train/list membership equality; map basename only to current v1 images/train and labels/train; selected SHA must match v1 manifest",
            "source_train_paths_were_rewritten": False,
        },
        "data_access": {"opened_original_Val_images_or_labels": False,
                        "opened_original_Test_images_or_labels": False,
                        "read_only_candidate_train_headers_and_labels": len(candidates),
                        "selected_train_images_labels_rehashed_and_copied": len(entries),
                        "copy_kind": "independent byte-for-byte physical copies; no links",
                        "cache_scope": "Any Ultralytics label/image cache must stay in E09 isolated integration_data",
                        "original_data_written": False},
        "scale_definition": "d640=sqrt((normalized_w*original_W*g)*(normalized_h*original_H*g)); g=min(640/original_W,640/original_H). Original letterbox scale for grouping; training augmented GT remains authoritative for KD.",
        "flags_scope": "Small/Occluded/Blurred are image-level flags only and are never assigned to individual boxes",
        "selection_scope": "Diagnostic quota sample, not representative prevalence and not an independent generalization test; source stereo/time correlation remains",
        "counts": counts,
        "dataset_yaml": str(yaml_path.relative_to(root)),
        "validation_placeholder": "val uses this same Train-only physical view solely for Ultralytics setup; no Val/Test metrics permitted",
        "entries": entries,
    }
    yaml_text = ("# E09 integration: exclusively v1 Train copies.\n"
                 "# val is a Train-only setup placeholder; never run validation metrics.\n"
                 f"path: {view}\ntrain: images/train\nval: images/train\n"
                 "nc: 1\nnames:\n  0: football\n")
    with yaml_path.open("x", encoding="utf-8") as stream:
        stream.write(yaml_text)
    result["dataset_yaml_sha256"] = sha256(yaml_path)
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Explicitly materialize the fixed Train-only view")
    args = parser.parse_args()
    if not args.prepare:
        parser.error("Use --prepare; this script never overwrites existing outputs")
    result = prepare_subset()
    print(json.dumps({"manifest": str(E09 / "train_subset_manifest.json"),
                      "dataset_yaml": str(E09 / "dataset.train-only.yaml"),
                      "counts": result["counts"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
