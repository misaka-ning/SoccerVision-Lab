"""Benchmark K230 KModel latency on an offline image.

Run from CanMV with ``mpremote ... run canmv_benchmark.py``.  The benchmark
keeps image loading outside the timed region and reports milliseconds/frame
and FPS for KPU-only and end-to-end AI2D+KPU paths.
"""
import gc
import image
import nncase_runtime as nn
import time
import ulab.numpy as np

KMODEL = globals().get("KMODEL", "/sdcard/yolo11_multitask_trained.kmodel")
IMAGE = globals().get("IMAGE", "/sdcard/eval_ball_goalpost_line.jpg")
MODEL_H = globals().get("MODEL_H", 384)
MODEL_W = globals().get("MODEL_W", 640)
WARMUP = globals().get("WARMUP", 5)
ITERATIONS = globals().get("ITERATIONS", 30)


def elapsed_us(start, end):
    return time.ticks_diff(end, start)


def stats(values):
    values = sorted(values)
    total = sum(values)
    mean = total / len(values)
    return {
        "n": len(values),
        "mean_ms": mean / 1000.0,
        "min_ms": values[0] / 1000.0,
        "max_ms": values[-1] / 1000.0,
        "fps_mean": 1000000.0 / mean,
        "p50_ms": values[len(values) // 2] / 1000.0,
        "p90_ms": values[int(len(values) * 0.9) - 1] / 1000.0,
    }


def prepare_image():
    src = image.Image(IMAGE).to_rgb888()
    w, h = src.width(), src.height()
    hwc = src.to_numpy_ref()
    flat = hwc.reshape((h * w, 3)).transpose()
    chw = flat.copy().reshape((3, h, w))
    ai = nn.ai2d()
    ai.set_dtype(nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT, np.uint8, np.uint8)
    ai.set_resize_param(True, nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
    builder = ai.build([1, 3, h, w], [1, 3, MODEL_H, MODEL_W])
    input_tensor = nn.from_numpy(chw.reshape((1, 3, h, w)))
    output_u8 = np.zeros((1, 3, MODEL_H, MODEL_W), dtype=np.uint8)
    output_tensor = nn.from_numpy(output_u8)
    # Do one conversion outside timing to obtain the fixed input used by the
    # KPU-only test.
    builder.run(input_tensor, output_tensor)
    output_u8 = output_tensor.to_numpy()
    model_input = output_u8 * (1.0 / 255.0)
    del src, hwc, flat, chw, ai, output_u8
    gc.collect()
    return w, h, builder, input_tensor, output_tensor, model_input


def main():
    source_w, source_h, builder, ai_input, ai_output, model_input = prepare_image()
    print("image", source_w, source_h, "model_input", model_input.shape, model_input.dtype)
    kpu = nn.kpu()
    kpu.load_kmodel(KMODEL)
    input_tensor = nn.from_numpy(model_input)

    # Warmup avoids measuring first-run cache and allocator effects.
    for _ in range(WARMUP):
        kpu.set_input_tensor(0, input_tensor)
        kpu.run()
        for i in range(kpu.outputs_size()):
            out = kpu.get_output_tensor(i).to_numpy()
            del out
    gc.collect()

    pure = []
    for _ in range(ITERATIONS):
        kpu.set_input_tensor(0, input_tensor)
        t0 = time.ticks_us()
        kpu.run()
        t1 = time.ticks_us()
        pure.append(elapsed_us(t0, t1))

    with_outputs = []
    for _ in range(ITERATIONS):
        t0 = time.ticks_us()
        kpu.set_input_tensor(0, input_tensor)
        kpu.run()
        for i in range(kpu.outputs_size()):
            out = kpu.get_output_tensor(i).to_numpy()
            del out
        t1 = time.ticks_us()
        with_outputs.append(elapsed_us(t0, t1))

    # Full path: resize source tensor, read AI2D output, normalize, KPU, and
    # copy both outputs.  Reuse the same source tensor and output tensor.
    ai2d_only = []
    for _ in range(ITERATIONS):
        t0 = time.ticks_us()
        builder.run(ai_input, ai_output)
        t1 = time.ticks_us()
        ai2d_only.append(elapsed_us(t0, t1))

    full = []
    for _ in range(ITERATIONS):
        t0 = time.ticks_us()
        builder.run(ai_input, ai_output)
        u8 = ai_output.to_numpy()
        x = u8 * (1.0 / 255.0)
        kpu.set_input_tensor(0, nn.from_numpy(x))
        kpu.run()
        for i in range(kpu.outputs_size()):
            out = kpu.get_output_tensor(i).to_numpy()
            del out
        t1 = time.ticks_us()
        full.append(elapsed_us(t0, t1))
        del u8, x
    del ai_input, ai_output

    print("RESULT pure_kpu", stats(pure))
    print("RESULT kpu_with_output_copy", stats(with_outputs))
    print("RESULT ai2d_resize", stats(ai2d_only))
    print("RESULT ai2d_normalize_kpu_output_copy", stats(full))
    print("NOTE full benchmark excludes JPEG decode and image HWC->NCHW conversion; those are one-time/software camera-path costs")
    del input_tensor, model_input, builder, kpu
    gc.collect(); nn.shrink_memory_pool()


if __name__ == "__main__":
    main()
