"""Measure the real CanMV camera -> KPU inference pipeline.

The sensor's RGBP888 channel is configured directly at 384x288, matching the
uint8-NCHW optimized KModel, so no JPEG or Python float normalization is in
the timed path. Display composition is intentionally omitted; this reports
camera capture plus model inference/output readback.
"""
import gc
import time
import ulab.numpy as np
import nncase_runtime as nn
from libs.PipeLine import PipeLine

KMODEL = "/sdcard/yolo11_multitask_384x288_uint8_nchw.kmodel"
W, H = 384, 288
WARMUP, N = 10, 100


def stats(values):
    values = sorted(values)
    mean = sum(values) / len(values)
    return {"n": len(values), "mean_ms": mean / 1000.0,
            "min_ms": values[0] / 1000.0, "max_ms": values[-1] / 1000.0,
            "p50_ms": values[len(values) // 2] / 1000.0,
            "p90_ms": values[int(len(values) * 0.9) - 1] / 1000.0,
            "fps": 1000000.0 / mean}


def main():
    pl = PipeLine(rgb888p_size=[W, H], display_mode="virt", display_size=[W, H])
    pl.create(fps=60, to_ide=False)
    kpu = nn.kpu(); kpu.load_kmodel(KMODEL)
    frame = pl.get_frame()
    print("frame_shape", frame.shape, "frame_dtype", frame.dtype)
    if tuple(frame.shape) != (3, H, W):
        raise RuntimeError("expected RGBP888 NCHW-like frame (3,H,W), got %r" % (frame.shape,))
    inp = nn.from_numpy(frame)
    for _ in range(WARMUP):
        kpu.set_input_tensor(0, inp); kpu.run()
        for i in range(kpu.outputs_size()):
            z = kpu.get_output_tensor(i).to_numpy(); del z
        frame = pl.get_frame(); inp = nn.from_numpy(frame)
    gc.collect()

    capture = []
    for _ in range(N):
        t0 = time.ticks_us(); frame = pl.get_frame(); t1 = time.ticks_us()
        capture.append(time.ticks_diff(t1, t0))

    infer = []
    end_to_end = []
    for _ in range(N):
        t0 = time.ticks_us()
        frame = pl.get_frame()
        t1 = time.ticks_us()
        inp = nn.from_numpy(frame)
        kpu.set_input_tensor(0, inp)
        t2 = time.ticks_us()
        kpu.run()
        t3 = time.ticks_us()
        for i in range(kpu.outputs_size()):
            z = kpu.get_output_tensor(i).to_numpy(); del z
        t4 = time.ticks_us()
        capture.append(time.ticks_diff(t1, t0))
        infer.append(time.ticks_diff(t3, t2))
        end_to_end.append(time.ticks_diff(t4, t0))

    print("RESULT camera_snapshot", stats(capture[-N:]))
    print("RESULT pure_kpu", stats(infer))
    print("RESULT camera_plus_kpu_output_copy", stats(end_to_end))
    print("NOTE display composition and OSD drawing are excluded")
    kpu.__del__(); pl.destroy(); gc.collect(); nn.shrink_memory_pool()


if __name__ == "__main__":
    main()
