"""Export and smoke-test a trained YOLO11 multitask checkpoint as ONNX.

The training script stores the *whole* ``YOLO11MultiTask.state_dict()`` under
``checkpoint["model"]``.  That is different from the Ultralytics base
checkpoint used to construct the network, so export must instantiate the base
network first and then restore the multitask state dict.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from multitask_model import YOLO11MultiTask


class ExportWrapper(nn.Module):
    def __init__(self, model: YOLO11MultiTask) -> None:
        super().__init__()
        self.model = model
        self.model.detector.export = True

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.model.detector(images)
        detections = output[0] if isinstance(output, tuple) else output
        return detections, self.model.segmentation_head(self.model._p3, images.shape[-2:])


def main() -> None:
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--weights", type=Path,
        default=root / "runs" / "yolo_total100" / "yolo11_multitask.pt",
        help="trained multitask checkpoint produced by train_multitask.py",
    )
    parser.add_argument(
        "--base-weights", type=Path, default=root / "yolo" / "yolo11n.pt",
        help="Ultralytics YOLO11n checkpoint used only to build the network",
    )
    parser.add_argument(
        "--output", type=Path, default=root / "runs" / "yolo11_multitask.onnx",
    )
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    args = parser.parse_args()

    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(f"{args.weights} is not a multitask checkpoint with a 'model' state dict")

    model = YOLO11MultiTask(args.base_weights, device="cpu").eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    wrapper = ExportWrapper(model).eval()
    sample = torch.zeros(1, 3, args.height, args.width)
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(wrapper, sample, out, input_names=["images"],
                      output_names=["detections", "white_line_logits"],
                      opset_version=17, do_constant_folding=True)
    print(f"wrote {out} ({out.stat().st_size / 1024**2:.1f} MiB)")
    import onnx
    import onnxruntime as ort
    onnx.checker.check_model(str(out))
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    result = session.run(None, {"images": sample.numpy()})
    print("input:", session.get_inputs()[0].shape)
    print("outputs:", [(name.name, tuple(x.shape)) for name, x in zip(session.get_outputs(), result)])


if __name__ == "__main__":
    main()
