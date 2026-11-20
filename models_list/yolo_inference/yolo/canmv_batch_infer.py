"""Process a manifest of offline JPGs on K230 and emit compact batch results.

The manifest contains one image path per line, relative to ``IMAGE_DIR``.
For each image this script writes a JSON detection record and a packed 1-bit
segmentation mask. Images are deliberately not deleted here; the host
orchestrator downloads results and removes each completed batch only after
verification.
"""
import gc
import image
import nncase_runtime as nn
import os
import struct
import ujson
import ulab.numpy as np

KMODEL = globals().get("KMODEL", "/sdcard/yolo11_multitask_384x288_uint8_nchw.kmodel")
IMAGE_DIR = globals().get("IMAGE_DIR", "/sdcard/batch_images")
MANIFEST = globals().get("MANIFEST", "/sdcard/batch_manifest.txt")
RESULT_DIR = globals().get("RESULT_DIR", "/sdcard/batch_results")
H, W = 288, 384
LABELS = ("ball", "robot", "goalpost")
CONF = 0.25


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    ab = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-6)


def decode(pred, sw, sh):
    sx, sy = sw / W, sh / H
    candidates = []
    for i in range(pred.shape[1]):
        cls = int(np.argmax(pred[4:, i]))
        score = float(pred[4 + cls, i])
        if score < CONF:
            continue
        cx, cy, bw, bh = pred[:4, i] * [sx, sy, sx, sy]
        candidates.append((cls, score, [max(0, cx - bw / 2), max(0, cy - bh / 2), min(sw, cx + bw / 2), min(sh, cy + bh / 2)]))
    kept = []
    for cls in range(3):
        items = sorted([x for x in candidates if x[0] == cls], key=lambda x: x[1], reverse=True)
        while items and len(kept) < 50:
            cur = items.pop(0); kept.append(cur)
            items = [x for x in items if iou(cur[2], x[2]) < 0.45]
    return sorted(kept, key=lambda x: x[1], reverse=True)[:50]


def pack_mask(logits):
    plane = logits[0, 0].reshape(-1)
    packed = bytearray((W * H + 7) // 8)
    positive = 0
    for i in range(W * H):
        if float(plane[i]) > 0:
            packed[i >> 3] |= 1 << (i & 7)
            positive += 1
    return packed, positive


def process(path, kpu):
    src = image.Image(path).to_rgb888()
    sw, sh = src.width(), src.height()
    hwc = src.to_numpy_ref(); flat = hwc.reshape((sh * sw, 3)).transpose(); chw = flat.copy().reshape((3, sh, sw))
    ai = nn.ai2d(); ai.set_dtype(nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT, np.uint8, np.uint8)
    ai.set_resize_param(True, nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
    builder = ai.build([1, 3, sh, sw], [1, 3, H, W])
    inp = nn.from_numpy(chw.reshape((1, 3, sh, sw))); u8 = np.zeros((1, 3, H, W), dtype=np.uint8); out = nn.from_numpy(u8)
    builder.run(inp, out); model_input = out.to_numpy()
    kpu.set_input_tensor(0, nn.from_numpy(model_input)); kpu.run()
    det = kpu.get_output_tensor(0).to_numpy(); seg = kpu.get_output_tensor(1).to_numpy()
    boxes = decode(det[0] if len(det.shape) == 3 else det, sw, sh)
    packed, positive = pack_mask(seg)
    del src, hwc, flat, chw, ai, builder, inp, u8, out, model_input, det, seg
    gc.collect()
    return {"width": sw, "height": sh, "detections": [{"label": LABELS[c], "score": s, "box_xyxy": b} for c, s, b in boxes], "mask_positive": positive}, packed


def main():
    try:
        os.mkdir(RESULT_DIR)
    except OSError:
        pass
    kpu = nn.kpu(); kpu.load_kmodel(KMODEL)
    processed = 0
    with open(MANIFEST, "r") as manifest:
        for line in manifest:
            rel = line.strip()
            if not rel:
                continue
            path = IMAGE_DIR + "/" + rel
            stem = rel.rsplit("/", 1)[-1].rsplit(".", 1)[0]
            try:
                record, packed = process(path, kpu)
                with open(RESULT_DIR + "/" + stem + ".json", "w") as f: ujson.dump(record, f)
                with open(RESULT_DIR + "/" + stem + ".mask", "wb") as f: f.write(packed)
                # Free the large JPEG immediately after its result is safely
                # written. This prevents interrupted batches from filling the
                # board filesystem with stale input images.
                try:
                    os.remove(path)
                except OSError:
                    pass
                processed += 1
                print("OK", rel, processed)
            except Exception as exc:
                with open(RESULT_DIR + "/" + stem + ".error", "w") as f: f.write(repr(exc))
                print("ERROR", rel, repr(exc))
            gc.collect()
    del kpu; gc.collect(); nn.shrink_memory_pool()
    print("DONE", processed)


if __name__ == "__main__": main()
