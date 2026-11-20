"""Real YOLO26 structures + synthetic batches only; never invokes Trainer.train()."""

from __future__ import annotations

from copy import deepcopy
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from ultralytics.cfg import get_cfg
from ultralytics.nn.distill_model import DistillationModel
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import ModelEMA, strip_optimizer

from frkd.contract import verify_library_contract
from frkd.functional import decode_teacher_boxes, foreground_weights, level_loss, prepare_gt
from frkd.model import ForegroundReliabilityDistillationModel as FRKD


def random_models(imgsz=64):
    """Use installed architecture YAML, not any project checkpoint."""
    import ultralytics
    from ultralytics.utils import YAML

    torch.manual_seed(7301)
    yaml = YAML.load(Path(ultralytics.__file__).parent / "cfg/models/26/yolo26.yaml")
    result = []
    for scale in ("s", "n"):
        cfg = deepcopy(yaml)
        cfg.update(scale=scale, nc=1)
        model = DetectionModel(cfg, nc=1, verbose=False)
        model.args = get_cfg(overrides={"imgsz": imgsz, "dis": 6.0, "nms": True})
        model.names = {0: "football"}
        model.end2end = False
        result.append(model)
    return result


def synthetic_batch(device="cpu", empty=False, hw=(64, 64)):
    generator = torch.Generator().manual_seed(89)
    return {
        "img": torch.rand(2, 3, *hw, generator=generator).to(device),
        "batch_idx": torch.empty(0, device=device) if empty else torch.tensor([0., 0.], device=device),
        "cls": torch.empty(0, 1, device=device) if empty else torch.zeros(2, 1, device=device),
        "bboxes": torch.empty(0, 4, device=device) if empty else torch.tensor(
            [[.35, .4, .3, .3], [.7, .7, .15, .15]], device=device
        ),
        # A deliberately unusable path: the loss must only use this already augmented batch.
        "im_file": ["/must/not/read/original0.png", "/must/not/read/original1.png"],
    }


class RealModelIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.teacher, cls.student = random_models()

    def model(self, variant="A3", device="cpu"):
        return FRKD(deepcopy(self.teacher).to(device), deepcopy(self.student).to(device), variant=variant)

    def test_native_projectors_features_and_teacher_freezing_are_preserved(self):
        model = self.model()
        self.assertIsInstance(model, DistillationModel)
        self.assertEqual(model.feats_idx, [16, 19, 22, 23])
        self.assertEqual(sum(p.numel() for p in model.projector.parameters()), 517888)
        self.assertEqual(sum(p.numel() for p in model.student_model.parameters()), 2504190)
        for projector in model.projector:
            self.assertEqual([type(m) for m in projector], [torch.nn.Conv2d, torch.nn.ReLU, torch.nn.Conv2d])
        model.train()
        self.assertFalse(model.teacher_model.training)
        self.assertTrue(all(not p.requires_grad for p in model.teacher_model.parameters()))

    def test_all_variants_preserve_gt_loss_and_batch_scale_and_backward(self):
        for variant in ("A2", "A3", "A4"):
            with self.subTest(variant=variant):
                model = self.model(variant)
                batch = synthetic_batch()
                teacher_before = {k: v.clone() for k, v in model.teacher_model.state_dict().items()}
                original = model.student_model.loss
                captured = {}

                def record_gt(data, predictions):
                    self.assertIs(data, batch)
                    result = original(data, predictions)
                    captured["regular"] = result[0].detach().clone()
                    return result

                model.student_model.loss = record_gt
                losses, items = model(batch)
                self.assertTrue(torch.equal(losses[:-1].detach(), captured["regular"]))
                self.assertTrue(torch.equal(losses[-1].detach(), items["dis_loss"].squeeze() * 2))
                kd = sum(row["loss"] for row in model.last_frkd_stats) * 6
                torch.testing.assert_close(items["dis_loss"].squeeze(), kd)
                losses.sum().backward()
                for module in (model.student_model, model.projector):
                    grads = [p.grad for p in module.parameters() if p.grad is not None]
                    self.assertTrue(grads)
                    self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))
                    self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0)
                for key, value in model.teacher_model.state_dict().items():
                    self.assertTrue(torch.equal(value, teacher_before[key]))
                self.assertTrue(all(p.grad is None for p in model.teacher_model.parameters()))
                self.assertEqual(model._teacher_feats, {})
                self.assertEqual(model._student_feats, {})

    def test_entire_empty_batch_keeps_detection_negative_supervision(self):
        for variant in ("A2", "A3", "A4"):
            with self.subTest(variant=variant):
                model = self.model(variant)
                losses, items = model(synthetic_batch(empty=True))
                self.assertEqual(float(items["dis_loss"]), 0)
                self.assertGreater(float(losses[:-1].sum().detach()), 0)
                losses.sum().backward()
                self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum() > 0)
                                    for p in model.student_model.parameters()))
                self.assertTrue(all(p.grad is not None and bool((p.grad == 0).all())
                                    for p in model.projector.parameters()))

    def test_A2_default_does_not_decode_or_request_quality(self):
        model = self.model("A2")
        with patch("frkd.model.decode_teacher_boxes", side_effect=AssertionError("A2 must not decode q")), \
                patch("frkd.model.foreground_weights", wraps=foreground_weights) as geometry:
            losses, _ = model(synthetic_batch())
        self.assertTrue(bool(torch.isfinite(losses).all()))
        self.assertEqual(geometry.call_count, 3)
        for call in geometry.call_args_list:
            self.assertIsNone(call.args[3])
        for row in model.last_frkd_stats:
            self.assertFalse(row["geometry_computed"])
            for key in ("Q", "rho", "effective_mass_a3", "effective_mass_a4", "invalid_geometry_positions"):
                self.assertIsNone(row[key], key)

    def test_A2_opt_in_quality_diagnostics_do_not_change_losses(self):
        plain = self.model("A2")
        diagnostic = deepcopy(plain)
        diagnostic.diagnose_a2_quality = True
        data = synthetic_batch()
        with patch("frkd.model.decode_teacher_boxes", wraps=decode_teacher_boxes) as decode:
            baseline_loss, baseline_items = plain(data)
            decode.assert_not_called()
            diagnostic_loss, diagnostic_items = diagnostic(data)
            decode.assert_called_once()
        torch.testing.assert_close(baseline_loss, diagnostic_loss, rtol=0, atol=0)
        torch.testing.assert_close(baseline_items["dis_loss"], diagnostic_items["dis_loss"], rtol=0, atol=0)
        self.assertTrue(all(row["geometry_computed"] for row in diagnostic.last_frkd_stats))
        self.assertTrue(all(row["Q"] is not None for row in diagnostic.last_frkd_stats))

    def test_all_invalid_teacher_geometry_preserves_positive_GT_supervision(self):
        def force_invalid(raw, head):
            decoded = decode_teacher_boxes(raw, head).clone()
            decoded[..., 2] = decoded[..., 0] - 1.
            return decoded

        for variant in ("A3", "A4"):
            with self.subTest(variant=variant):
                model = self.model(variant)
                data = synthetic_batch()
                original = model.student_model.loss
                captured = {}

                def capture_gt(batch, predictions):
                    result = original(batch, predictions)
                    captured["det"] = result[0].detach().clone()
                    return result

                model.student_model.loss = capture_gt
                with patch("frkd.model.decode_teacher_boxes", side_effect=force_invalid):
                    losses, items = model(data)
                torch.testing.assert_close(losses[:-1].detach(), captured["det"], rtol=0, atol=0)
                self.assertGreater(float(losses[:-1].sum().detach()), 0.)
                self.assertEqual(float(items["dis_loss"]), 0.)
                for row in model.last_frkd_stats:
                    self.assertGreater(int(row["invalid_geometry_supported_positions"]), 0)
                    self.assertGreater(float(row["Z"]), 0.)
                    self.assertEqual(float(row["Q"]), 0.)
                losses.sum().backward()
                self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum() > 0)
                                    for p in model.student_model.parameters()))
                self.assertTrue(all(p.grad is not None and bool((p.grad == 0).all())
                                    for p in model.projector.parameters()))
                self.assertTrue(all(p.grad is None for p in model.teacher_model.parameters()))

    def test_dynamic_rectangular_grid_does_not_use_hardcoded_640(self):
        model = self.model()
        losses, _ = model(synthetic_batch(hw=(96, 128)))
        self.assertTrue(bool(torch.isfinite(losses).all()))
        self.assertEqual([row["stride"] for row in model.last_frkd_stats], [8., 16., 32.])

    def test_ema_teacher_free_validation_and_pickle_keep_variant(self):
        model = self.model("A4")
        ema = ModelEMA(model)
        self.assertIsNone(ema.ema.teacher_model)
        self.assertEqual(ema.ema.frkd_variant, "A4")
        batch = synthetic_batch()
        with torch.no_grad():
            losses, items = ema.ema.loss(batch)
        self.assertEqual(float(items["dis_loss"]), 0)
        self.assertTrue(bool(torch.isfinite(losses).all()))
        stream = io.BytesIO()
        torch.save(model, stream)
        stream.seek(0)
        restored = torch.load(stream, weights_only=False)
        self.assertEqual(restored.frkd_variant, "A4")
        self.assertEqual(len(restored._student_hooks), 4)
        self.assertTrue(bool(torch.isfinite(restored(batch)[0]).all()))

    def test_finalize_removes_training_modules_without_changing_student(self):
        model = self.model().eval()
        image = synthetic_batch()["img"]
        before = {k: v.clone() for k, v in model.student_model.state_dict().items()}
        with torch.no_grad():
            prediction = model(image)[0]
        plain = model.finalize_student()
        self.assertIsInstance(plain, DetectionModel)
        self.assertFalse(any("teacher_model" in k or "projector" in k for k in plain.state_dict()))
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in plain.state_dict().items()))
        with torch.no_grad():
            torch.testing.assert_close(plain(image)[0], prediction, rtol=0, atol=0)

    def test_native_strip_optimizer_recognizes_frkd_subclass(self):
        model = self.model("A2").eval()
        before = {k: v.half().clone() for k, v in model.student_model.state_dict().items()}
        with tempfile.TemporaryDirectory() as temp:
            source, final = Path(temp) / "wrapped.pt", Path(temp) / "student.pt"
            torch.save({"model": None, "ema": ModelEMA(model).ema, "train_args": {}}, source)
            strip_optimizer(source, s=str(final))
            plain = torch.load(final, weights_only=False)["model"]
        self.assertIsInstance(plain, DetectionModel)
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in plain.state_dict().items()))

    def test_nonfinite_input_fails_before_model_forward(self):
        model = self.model()
        batch = synthetic_batch()
        batch["img"][0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            model(batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_amp_real_yolo_backward(self):
        # One synthetic forward/backward, no optimizer step, no dataset and no training loop.
        for variant in ("A2", "A3", "A4"):
            with self.subTest(variant=variant):
                model = self.model(variant, "cuda")
                scaler = torch.amp.GradScaler("cuda", init_scale=8.)
                with torch.autocast("cuda", dtype=torch.float16):
                    losses, items = model(synthetic_batch("cuda"))
                self.assertEqual(items["dis_loss"].dtype, torch.float32)
                scaler.scale(losses.sum()).backward()
                for module in (model.student_model, model.projector):
                    grads = [p.grad for p in module.parameters() if p.grad is not None]
                    self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))
                    self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0)
                self.assertTrue(all(p.grad is None for p in model.teacher_model.parameters()))
                del model, losses, items


class Contract(unittest.TestCase):
    def test_audited_library_contract_matches(self):
        self.assertEqual(verify_library_contract()["version"], "8.4.173")

    def test_invalid_variant_rejected(self):
        with self.assertRaisesRegex(ValueError, "variant"):
            FRKD(None, None, variant="native")

    def test_actual_ultralytics_flip_letterbox_format_produces_gt_used_by_loss(self):
        import numpy as np
        from ultralytics.data.augment import Format, LetterBox, RandomFlip
        from ultralytics.utils.instance import Instances

        original = np.array([[8., 4., 24., 20.]], dtype=np.float32)
        labels = {"img": np.zeros((32, 64, 3), dtype=np.uint8),
                  "cls": np.zeros((1, 1), dtype=np.float32),
                  "instances": Instances(original.copy(), bbox_format="xyxy", normalized=False)}
        labels = RandomFlip(p=1., direction="horizontal")(labels)
        labels = LetterBox(new_shape=(64, 64))(labels)
        formatted = Format(bbox_format="xywh", normalize=True)(labels)
        batch = {"img": formatted["img"].float().unsqueeze(0) / 255,
                 "batch_idx": formatted["batch_idx"], "cls": formatted["cls"],
                 "bboxes": formatted["bboxes"], "ori_shape": (32, 64),
                 "im_file": ["/must/not/open/original.txt"]}
        actual = prepare_gt(batch)[0]
        # Flip around W=64, then pad 16 pixels vertically. Raw GT is deliberately different.
        torch.testing.assert_close(actual, torch.tensor([[40., 20., 56., 36.]]), rtol=0, atol=0)
        self.assertFalse(torch.equal(actual, torch.from_numpy(original)))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_amp_scaled_gradient_overflow_skips_then_recovers(self):
        # E06's audited smoke encountered scaled-gradient overflow. Exercise the
        # same native GradScaler control flow without hiding Inf or doing a YOLO update.
        projector = torch.nn.Conv2d(1, 1, 1, bias=False).cuda()
        with torch.no_grad():
            projector.weight.fill_(1.)
        optimizer = torch.optim.SGD(projector.parameters(), lr=.01)
        scaler = torch.amp.GradScaler("cuda", init_scale=65536.)
        source = torch.ones(1, 1, 1, 1, device="cuda")
        teacher = torch.zeros_like(source)
        weight = torch.ones(1, 1, device="cuda")
        skipped, updates = 0, 0
        for _ in range(8):
            optimizer.zero_grad(set_to_none=True)
            before = projector.weight.detach().clone()
            with torch.autocast("cuda", dtype=torch.float16):
                loss, _ = level_loss(projector(source), teacher, weight, weight, weight, "A3")
            self.assertTrue(bool(torch.isfinite(loss)))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            finite = bool(torch.isfinite(projector.weight.grad).all())
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if finite:
                self.assertFalse(torch.equal(projector.weight, before))
                updates += 1
                break
            self.assertTrue(torch.equal(projector.weight, before))
            self.assertLess(scaler.get_scale(), old_scale)
            skipped += 1
        self.assertGreater(skipped, 0)
        self.assertEqual(updates, 1)


if __name__ == "__main__":
    unittest.main()
