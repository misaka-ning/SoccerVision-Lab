"""Measure the real CanMV camera -> KPU inference pipeline.

The sensor's RGBP888 channel is configured directly at 512x384, matching the
uint8-NCHW optimized KModel, so no JPEG or Python float normalization is in
the timed path. Display composition is intentionally omitted; this reports
camera capture plus model inference/output readback.
"""
import gc
import time
import ulab.numpy as np
import nncase_runtime as nn
from libs.PipeLine import PipeLine

W = globals().get("W",512)
H = globals().get("H",384)
KMODEL = "/sdcard/yolo11_multitask_%dx%d_uint8_nchw.kmodel" % (W,H)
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
    kpu = nn.kpu()
    try:
        measure(pl,kpu)
    finally:
        kpu.__del__()
        pl.destroy()
        gc.collect()
        nn.shrink_memory_pool()

def measure(pl,kpu):
    print("BENCHMARK",W,H)
    gc.collect()
    print("GC_BEFORE",gc.mem_alloc(),gc.mem_free())
    pl.create(fps=60, to_ide=False)
    kpu.load_kmodel(KMODEL)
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
    infer_output = []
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
        infer_output.append(time.ticks_diff(t4, t2))

    print("RESULT camera_snapshot", stats(capture[-N:]))
    print("RESULT pure_kpu", stats(infer))
    print("RESULT kpu_plus_output_copy", stats(infer_output))
    print("RESULT camera_plus_kpu_output_copy", stats(end_to_end))
    print("NOTE display composition and OSD drawing are excluded")
    print("GC_AFTER_TIMING",gc.mem_alloc(),gc.mem_free())
    if W==512:
        start=time.ticks_ms()
        for j in range(2000):
            frame=pl.get_frame(); inp=nn.from_numpy(frame)
            kpu.set_input_tensor(0,inp); kpu.run()
            for i in range(kpu.outputs_size()):
                z=kpu.get_output_tensor(i).to_numpy(); del z
            if (j+1)%200==0:
                gc.collect()
                print("STABILITY",j+1,time.ticks_diff(time.ticks_ms(),start),gc.mem_alloc(),gc.mem_free())
        print("STABILITY_DONE",2000)
    print("MEMORY_NOTE GC heap excludes KPU and media allocations; not system peak memory")


if __name__ == "__main__":
    main()
