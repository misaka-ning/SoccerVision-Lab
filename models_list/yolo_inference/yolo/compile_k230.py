"""Compile the trained multitask ONNX model to a K230 KModel with nncase.

This script intentionally keeps preprocessing outside the graph.  The ONNX
model therefore receives float32 NCHW tensors in RGB order, scaled to [0, 1],
matching ``train_multitask.py`` and ``export_multitask.py``.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image

import nncase


def read_calibration_images(folder: Path, height: int, width: int, count: int, *, uint8_nhwc: bool = False) -> list[np.ndarray]:
    files = sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.jpeg")) + sorted(folder.glob("*.png"))
    if not files:
        raise FileNotFoundError(f"no calibration images found in {folder}")
    result: list[np.ndarray] = []
    for path in files[:count]:
        with Image.open(path) as image:
            image = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
            array = np.asarray(image, dtype=np.uint8 if uint8_nhwc else np.float32)
            if not uint8_nhwc:
                array = array.transpose(2, 0, 1) / 255.0
        result.append(array[None, ...])
    return result


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=root / "runs" / "yolo11_multitask_trained.onnx")
    parser.add_argument("--output", type=Path, default=root / "runs" / "yolo11_multitask_trained.kmodel")
    parser.add_argument(
        "--calibration-dir", type=Path,
        default=root / "yolo" / "train10_visualize" / "valid_random16",
    )
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--dump-dir", type=Path, default=root / "runs" / "nncase_dump")
    parser.add_argument("--preprocess-uint8", action="store_true",
                        help="embed uint8 NHWC -> float32 NCHW [0,1] preprocessing in KModel")
    parser.add_argument("--preprocess-layout", choices=("NHWC", "NCHW"), default="NHWC")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.dump_dir.mkdir(parents=True, exist_ok=True)
    calibration = read_calibration_images(args.calibration_dir, args.height, args.width, args.samples,
                                           uint8_nhwc=args.preprocess_uint8)
    if args.preprocess_uint8 and args.preprocess_layout == "NCHW":
        calibration = [x.transpose(0, 3, 1, 2) for x in calibration]

    compile_options = nncase.CompileOptions()
    compile_options.target = "k230"
    compile_options.dump_ir = False
    compile_options.dump_asm = True
    compile_options.dump_dir = str(args.dump_dir)
    compile_options.preprocess = args.preprocess_uint8
    if compile_options.preprocess:
        compile_options.input_type = "uint8"
        compile_options.input_shape = ([1, args.height, args.width, 3]
                                       if args.preprocess_layout == "NHWC"
                                       else [1, 3, args.height, args.width])
        compile_options.input_range = [0, 1]
        compile_options.input_layout = args.preprocess_layout
        compile_options.swapRB = False
        compile_options.mean = [0, 0, 0]
        compile_options.std = [1, 1, 1]
        compile_options.letterbox_value = 0

    compiler = nncase.Compiler(compile_options)
    with args.model.open("rb") as stream:
        compiler.import_onnx(stream.read(), nncase.ImportOptions())

    ptq_options = nncase.PTQTensorOptions()
    ptq_options.quant_type = "uint8"
    ptq_options.w_quant_type = "uint8"
    ptq_options.calibrate_method = "Kld"
    ptq_options.finetune_weights_method = "NoFineTuneWeights"
    ptq_options.samples_count = len(calibration)
    ptq_options.set_tensor_data([calibration])
    compiler.use_ptq(ptq_options)

    print(f"compiling {args.model} with {len(calibration)} calibration samples", flush=True)
    compiler.compile()
    model = compiler.gencode_tobytes()
    args.output.write_bytes(model)
    print(f"wrote {args.output} ({len(model) / 1024**2:.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
