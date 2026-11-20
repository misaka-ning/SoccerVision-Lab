"""Offline CanMV inference for the trained YOLO11 multitask KModel.

Copy this file to ``/sdcard`` on a CanMV K230 board and run it from the
MicroPython REPL.  It reads one JPG, resizes it to the exact 384x640 shape
used during training, runs the two-output KModel, draws detections on the
original image, and writes a PGM white-line mask.

The KModel was compiled with a float32 NCHW input and no embedded
preprocessing.  AI2D performs the resize as uint8; the resized tensor is then
converted to float32 and divided by 255 before being passed to the KPU.
"""
import gc
import image
import nncase_runtime as nn
import ulab.numpy as np
import struct


KMODEL_PATH = globals().get("KMODEL_PATH", "/sdcard/yolo11_multitask_trained.kmodel")
SAMPLE_NAME = globals().get("SAMPLE_NAME", "hust__valid__2015")
IMAGE_PATH = globals().get("IMAGE_PATH", "/sdcard/" + SAMPLE_NAME + ".jpg")
RESULT_PATH = globals().get("RESULT_PATH", "/sdcard/" + SAMPLE_NAME + "_result.jpg")
MASK_PATH = globals().get("MASK_PATH", "/sdcard/" + SAMPLE_NAME + "_white_line.pgm")
DET_RAW_PATH = globals().get("DET_RAW_PATH", "/sdcard/" + SAMPLE_NAME + "_k230_detections.bin")
SEG_RAW_PATH = globals().get("SEG_RAW_PATH", "/sdcard/" + SAMPLE_NAME + "_k230_seg_logits.bin")
MODEL_W = 640
MODEL_H = 384
LABELS = ("ball", "robot", "goalpost")
CONF_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45
MAX_DETECTIONS = 50


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-6)


def decode_detections(output, source_w, source_h):
    """Decode Ultralytics export output shaped (1, 7, 5040).

    Channels are xywh followed by one score channel per class.  Coordinates
    are in the 640x384 model space because training used direct resizing (no
    letterbox padding).
    """
    pred = output[0]
    count = pred.shape[1]
    sx, sy = source_w / MODEL_W, source_h / MODEL_H
    candidates = []
    for i in range(count):
        best_cls = -1
        best_score = CONF_THRESHOLD
        for cls in range(len(LABELS)):
            score = float(pred[4 + cls, i])
            if score > best_score:
                best_cls, best_score = cls, score
        if best_cls < 0:
            continue
        cx = float(pred[0, i]) * sx
        cy = float(pred[1, i]) * sy
        bw = float(pred[2, i]) * sx
        bh = float(pred[3, i]) * sy
        box = [max(0.0, cx - bw / 2), max(0.0, cy - bh / 2),
               min(float(source_w), cx + bw / 2), min(float(source_h), cy + bh / 2)]
        candidates.append((best_cls, best_score, box))

    kept = []
    for cls in range(len(LABELS)):
        items = [x for x in candidates if x[0] == cls]
        items.sort(key=lambda x: x[1], reverse=True)
        while items and len(kept) < MAX_DETECTIONS:
            current = items.pop(0)
            kept.append(current)
            items = [x for x in items if iou(current[2], x[2]) < NMS_THRESHOLD]
    kept.sort(key=lambda x: x[1], reverse=True)
    return kept[:MAX_DETECTIONS]


def write_mask_pgm(seg_logits):
    """Write a portable binary PGM mask at model resolution."""
    plane = seg_logits[0, 0].reshape(-1)
    mask = bytearray(MODEL_W * MODEL_H)
    positive = 0
    for i in range(len(mask)):
        if float(plane[i]) > 0.0:  # sigmoid(logit) > 0.5
            mask[i] = 255
            positive += 1
    with open(MASK_PATH, "wb") as stream:
        stream.write(("P5\n%d %d\n255\n" % (MODEL_W, MODEL_H)).encode())
        stream.write(mask)
    return positive, len(mask)


def write_float32_bin(path, values):
    """Write ulab float32 output without relying on ndarray.tofile()."""
    flat = values.reshape(-1)
    raw = bytearray(len(flat) * 4)
    for i in range(len(flat)):
        struct.pack_into("<f", raw, i * 4, float(flat[i]))
    with open(path, "wb") as stream:
        stream.write(raw)
    del raw, flat


def main():
    source = image.Image(IMAGE_PATH)
    rgb888 = source.to_rgb888()
    source_w, source_h = rgb888.width(), rgb888.height()
    print("image", source_w, source_h)

    # Convert HWC RGB888 to the NCHW layout expected by AI2D.
    hwc = rgb888.to_numpy_ref()
    flat = hwc.reshape((source_h * source_w, 3)).transpose()
    chw = flat.copy().reshape((3, source_h, source_w))

    ai2d = nn.ai2d()
    ai2d.set_dtype(nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT, np.uint8, np.uint8)
    ai2d.set_resize_param(True, nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
    builder = ai2d.build([1, 3, source_h, source_w], [1, 3, MODEL_H, MODEL_W])
    ai2d_input = nn.from_numpy(chw.reshape((1, 3, source_h, source_w)))
    resized_u8 = np.zeros((1, 3, MODEL_H, MODEL_W), dtype=np.uint8)
    resized_tensor = nn.from_numpy(resized_u8)
    builder.run(ai2d_input, resized_tensor)
    resized_u8 = resized_tensor.to_numpy()

    # KModel input is float32 [0, 1].  Release the full-resolution source
    # tensor before allocating the float32 model input.
    del builder, ai2d, ai2d_input, chw, flat, hwc
    gc.collect()
    # ulab ndarray does not implement NumPy's ``astype``; copy explicitly
    # into a float32 buffer and normalize in-place.
    # Arithmetic promotion performs the uint8 -> float32 conversion in ulab;
    # slice assignment between different ulab dtypes is not reliable on all
    # CanMV builds and can silently leave the destination at zero.
    model_input = resized_u8 * (1.0 / 255.0)
    print("input_raw", float(np.min(model_input)), float(np.max(model_input)),
          float(np.mean(model_input)))
    del resized_u8, resized_tensor
    gc.collect()

    kpu = nn.kpu()
    kpu.load_kmodel(KMODEL_PATH)
    kpu.set_input_tensor(0, nn.from_numpy(model_input))
    kpu.run()
    detections = kpu.get_output_tensor(0).to_numpy()
    seg_logits = kpu.get_output_tensor(1).to_numpy()
    del model_input
    write_float32_bin(DET_RAW_PATH, detections)
    write_float32_bin(SEG_RAW_PATH, seg_logits)

    print("det_raw", detections.shape, detections.dtype,
          "min", float(np.min(detections)), "max", float(np.max(detections)))
    print("det_scores", [(LABELS[i], float(np.max(detections[0, 4 + i])))
                           for i in range(len(LABELS))])
    print("seg_raw", seg_logits.shape, seg_logits.dtype,
          "min", float(np.min(seg_logits)), "max", float(np.max(seg_logits)))

    results = decode_detections(detections, source_w, source_h)
    print("detections", len(results))
    # JPEG-decoded images are read-only.  Make a mutable RGB565 copy for
    # drawing, then encode that copy back to JPEG for the result artifact.
    result_image = rgb888.copy()
    del source, rgb888
    gc.collect()
    colors = ((255, 0, 0), (0, 255, 0), (0, 0, 255))
    for cls, score, box in results:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        result_image.draw_rectangle(x1, y1, x2 - x1, y2 - y1, color=colors[cls], thickness=8)
        result_image.draw_string_advanced(x1, max(0, y1 - 48), 32,
                                    "%s %.3f" % (LABELS[cls], score),
                                    color=colors[cls])
        print(LABELS[cls], "%.4f" % score, x1, y1, x2, y2)

    positive, total = write_mask_pgm(seg_logits)
    print("white_line_pixels", positive, "/", total,
          "coverage", "%.4f" % (positive / float(total)))
    result_image.to_jpeg().save(RESULT_PATH)
    print("result", RESULT_PATH)
    print("mask", MASK_PATH)

    del detections, seg_logits, kpu, result_image
    gc.collect()
    nn.shrink_memory_pool()


if __name__ == "__main__":
    main()
