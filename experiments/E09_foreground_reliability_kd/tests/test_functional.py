"""Synthetic tensor tests for equations (1)--(6) and (9); no dataset/weights.

The small scalar oracle intentionally does not reuse production geometry or loss
helpers. Run with the pinned vision-studio runtime and unittest discovery.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from ultralytics.nn.distill_model import DistillationModel
from ultralytics.nn.modules.head import Detect

from frkd.functional import (
    decode_teacher_boxes,
    foreground_weights,
    level_loss,
    prepare_gt,
    teacher_classification_scores,
)


def batch(boxes, indices=None, *, hw=(48, 80), size=2):
    boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
    return {
        "img": torch.zeros(size, 3, *hw),
        "bboxes": boxes,
        "batch_idx": torch.zeros(len(boxes)) if indices is None else torch.tensor(indices, dtype=torch.float32),
        "cls": torch.zeros(len(boxes), 1),
        "im_file": ["/must/not/read/raw_labels.txt"] * size,
        "ori_shape": [(11, 17)] * size,
    }


def raw_prediction(*, batch_size=1, hws=((4, 8), (2, 4), (1, 2)), classes=1):
    count = sum(h * w for h, w in hws)
    return {
        "boxes": torch.ones(batch_size, 4, count),
        "scores": torch.zeros(batch_size, classes, count),
        "feats": [torch.zeros(batch_size, 8, h, w) for h, w in hws],
    }


def box_iou_scalar(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(
        0.0, b[2] - b[0]
    ) * max(0.0, b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def scalar_geometry_oracle(gt_by_image, hw, stride, predictions):
    masks, qualities = [], []
    for gt, predicted in zip(gt_by_image, predictions):
        mask, quality = [], []
        for y in range(hw[0]):
            for x in range(hw[1]):
                cell = (x * stride, y * stride, (x + 1) * stride, (y + 1) * stride)
                covers = [max(0.0, min(g[2], cell[2]) - max(g[0], cell[0])) * max(
                    0.0, min(g[3], cell[3]) - max(g[1], cell[1])
                ) / stride**2 for g in gt]
                supported = [g for g, coverage in zip(gt, covers) if coverage > 0]
                mask.append(max(covers, default=0.0))
                quality.append(max((box_iou_scalar(predicted[len(mask) - 1], g) for g in supported), default=0.0))
        masks.append(mask)
        qualities.append(quality)
    return torch.tensor(masks, dtype=torch.float32), torch.tensor(qualities, dtype=torch.float32)


class AugmentedGroundTruth(unittest.TestCase):
    def test_current_nonsquare_batch_coordinates_not_original_labels(self):
        data = batch([[.5, .5, .5, .5], [.25, .25, .25, .25]], [1, 0])
        before = {key: value.clone() for key, value in data.items() if isinstance(value, torch.Tensor)}
        data["bboxes"].requires_grad_()
        # Fail any attempt to read source labels or original image metadata from disk.
        with patch("builtins.open", side_effect=AssertionError("Must use augmented batch")):
            actual = prepare_gt(data)
        torch.testing.assert_close(actual[0], torch.tensor([[10., 6., 30., 18.]]))
        torch.testing.assert_close(actual[1], torch.tensor([[20., 12., 60., 36.]]))
        for tensor in actual:
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertFalse(tensor.requires_grad)
        for key, value in before.items():
            self.assertTrue(torch.equal(data[key], value), key)

    def test_clipping_boundary_and_removing_degenerate_boxes(self):
        data = batch([[0., .5, .2, .5], [1., 1., .2, .2], [.5, .5, 0., .2], [2., .5, .1, .1]], size=1)
        result = prepare_gt(data)[0]
        torch.testing.assert_close(result, torch.tensor([[0., 12., 8., 36.], [72., 43.2, 80., 48.]]))

    def test_mixed_and_entire_empty_batch(self):
        mixed = prepare_gt(batch([[.5, .5, .5, .5]], [1]))
        self.assertEqual(mixed[0].shape, (0, 4))
        self.assertEqual(mixed[1].shape, (1, 4))
        empty = prepare_gt(batch([]))
        self.assertEqual(len(empty), 2)
        self.assertTrue(all(t.shape == (0, 4) and t.dtype == torch.float32 for t in empty))

    def test_invalid_gt_metadata_is_rejected(self):
        cases = []
        for value in (float("nan"), float("inf"), -.1):
            data = batch([[.5, .5, .25, .25]])
            data["bboxes"][0, 2] = value
            cases.append(data)
        for index in (-1., 2., .5, float("nan")):
            data = batch([[.5, .5, .25, .25]])
            data["batch_idx"][0] = index
            cases.append(data)
        for category in (-1., 1., .5, float("inf")):
            data = batch([[.5, .5, .25, .25]])
            data["cls"][0] = category
            cases.append(data)
        data = batch([[.5, .5, .25, .25]])
        data["batch_idx"] = torch.zeros(0)
        cases.append(data)
        for index, data in enumerate(cases):
            with self.subTest(index=index), self.assertRaises(ValueError):
                prepare_gt(data)


class ForegroundGeometry(unittest.TestCase):
    def test_independent_oracle_multibatch_multibox_nonsquare_grid(self):
        gt = [torch.tensor([[1., 2., 11., 9.], [6., 0., 19., 14.]]), torch.empty(0, 4)]
        predictions = torch.tensor([
            [[0., 0., 8., 8.], [6., 0., 19., 14.], [16., 0., 24., 8.],
             [0., 8., 8., 16.], [6., 0., 19., 14.], [16., 8., 24., 16.]],
            [[0., 0., 8., 8.]] * 6,
        ])
        expected = scalar_geometry_oracle([g.tolist() for g in gt], (2, 3), 8., predictions.tolist())
        actual = foreground_weights(gt, (2, 3), 8., predictions)
        for result, oracle in zip(actual, expected):
            torch.testing.assert_close(result, oracle, atol=2e-7, rtol=1e-6)

    def test_positive_subcell_target_survives_on_all_intersecting_cells(self):
        gt = [torch.tensor([[7.999, 7.999, 8.001, 8.001]])]
        predicted = gt[0].repeat(4, 1).unsqueeze(0)
        mask, quality = foreground_weights(gt, (2, 2), 8., predicted)
        self.assertEqual(int((mask > 0).sum()), 4)
        self.assertGreater(float(mask.sum()), 0.)
        torch.testing.assert_close(quality, torch.ones(1, 4), rtol=1e-6, atol=1e-6)

    def test_overlapping_gt_uses_max_coverage_not_sum_or_union(self):
        gt = [torch.tensor([[0., 0., 6., 8.], [2., 0., 8., 8.]])]
        mask, quality = foreground_weights(gt, (1, 1), 8., gt[0][1:].unsqueeze(0))
        self.assertEqual(float(mask), .75)
        self.assertEqual(float(quality), 1.)

    def test_remote_gt_cannot_certify_unsupported_position(self):
        gt = [torch.tensor([[0., 0., 8., 8.], [16., 0., 24., 8.]])]
        predicted = gt[0][1:].repeat(3, 1).unsqueeze(0)
        mask, quality = foreground_weights(gt, (1, 3), 8., predicted)
        torch.testing.assert_close(mask, torch.tensor([[1., 0., 1.]]), rtol=0, atol=0)
        torch.testing.assert_close(quality, torch.tensor([[0., 0., 1.]]), rtol=0, atol=0)

    def test_exact_grid_boundary_does_not_support_touching_cell(self):
        gt = [torch.tensor([[0., 0., 8., 8.]])]
        predicted = gt[0].repeat(4, 1).unsqueeze(0)
        mask, quality = foreground_weights(gt, (2, 2), 8., predicted)
        torch.testing.assert_close(mask, torch.tensor([[1., 0., 0., 0.]]), rtol=0, atol=0)
        torch.testing.assert_close(quality, mask, rtol=0, atol=0)

    def test_empty_gt_and_zero_area_teacher_box_have_zero_quality(self):
        gt = [torch.empty(0, 4), torch.tensor([[0., 0., 8., 8.]])]
        predicted = torch.zeros(2, 1, 4)
        mask, quality = foreground_weights(gt, (1, 1), 8., predicted)
        torch.testing.assert_close(mask, torch.tensor([[0.], [1.]]), rtol=0, atol=0)
        self.assertTrue(bool((quality == 0).all()))

    def test_geometry_weights_detach_both_gt_and_teacher(self):
        gt = [torch.tensor([[1., 1., 7., 7.]], requires_grad=True)]
        predicted = torch.tensor([[[0., 0., 8., 8.]]], requires_grad=True)
        for tensor in foreground_weights(gt, (1, 1), 8., predicted):
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertFalse(tensor.requires_grad)

    def test_invalid_geometry_fails_loudly(self):
        gt = [torch.tensor([[0., 0., 8., 8.]])]
        cases = [
            (gt, (1, 1), 0., torch.zeros(1, 1, 4)),
            (gt, (1, 1), float("nan"), torch.zeros(1, 1, 4)),
            (gt, (1, 2), 8., torch.zeros(1, 1, 4)),
            # Finite reversed predictions now have q=0 (regression coverage in
            # test_geometry_contract); invalid coordinate *layout* still fails.
            (gt, (1, 1), 8., torch.zeros(1, 1, 5)),
            (gt, (1, 1), 8., torch.tensor([[[0., 0., float("inf"), 8.]]])),
            ([torch.tensor([[0., float("nan"), 8., 8.]])], (1, 1), 8., torch.zeros(1, 1, 4)),
        ]
        for index, args in enumerate(cases):
            with self.subTest(index=index), self.assertRaises(ValueError):
                foreground_weights(*args)


class TeacherOutputs(unittest.TestCase):
    def make_head(self):
        head = Detect(nc=1, reg_max=1, end2end=True, ch=(8, 16, 32))
        head.stride = torch.tensor([8., 16., 32.])
        head.xyxy = True
        return head

    def test_regression_decode_matches_native_head_and_independent_grid_oracle(self):
        head, raw = self.make_head(), raw_prediction(batch_size=2)
        count = raw["boxes"].shape[-1]
        raw["boxes"] = torch.stack([torch.arange(count, dtype=torch.float32) / 100 + v for v in (1., 2., 3., 4.)])[None].repeat(2, 1, 1)
        raw["boxes"].requires_grad_()
        actual = decode_teacher_boxes(raw, head)
        native = head._get_decode_boxes(raw).permute(0, 2, 1).detach()
        torch.testing.assert_close(actual, native, rtol=0, atol=0)
        expected, index = [], 0
        distances = raw["boxes"].detach()[0].T.tolist()
        for (height, width), stride in zip(((4, 8), (2, 4), (1, 2)), (8., 16., 32.)):
            for y in range(height):
                for x in range(width):
                    left, top, right, bottom = distances[index]
                    expected.append([(x + .5 - left) * stride, (y + .5 - top) * stride,
                                     (x + .5 + right) * stride, (y + .5 + bottom) * stride])
                    index += 1
        torch.testing.assert_close(actual[0], torch.tensor(expected), rtol=0, atol=0)
        self.assertEqual(actual.shape, (2, 42, 4))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertFalse(actual.requires_grad)

    def test_classification_averages_logits_before_sigmoid(self):
        many, one = raw_prediction(hws=((1, 2),)), raw_prediction(hws=((1, 2),))
        many["scores"] = torch.tensor([[[4., -8.]]], requires_grad=True)
        one["scores"] = torch.tensor([[[0., 2.]]], requires_grad=True)
        actual = teacher_classification_scores(many, one)
        expected = torch.tensor([[2., -3.]]).sigmoid()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        wrong = (many["scores"].sigmoid() + one["scores"].sigmoid()).squeeze(1) / 2
        self.assertGreater(float((actual - wrong).abs().min().detach()), .1)
        self.assertFalse(actual.requires_grad)

    def test_saturated_fp16_logits_are_averaged_in_fp32(self):
        many, one = raw_prediction(hws=((1, 1),)), raw_prediction(hws=((1, 1),))
        many["scores"] = torch.tensor([[[60000.]]], dtype=torch.float16)
        one["scores"] = torch.tensor([[[60000.]]], dtype=torch.float16)
        actual = teacher_classification_scores(many, one)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(float(actual), 1.)

    def test_invalid_teacher_outputs_and_head_contract_are_rejected(self):
        valid = raw_prediction()
        for key, value in (("boxes", float("nan")), ("scores", float("inf"))):
            raw = deepcopy(valid)
            raw[key].view(-1)[0] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                decode_teacher_boxes(raw, self.make_head())
        for bad_scores in (torch.empty(1, 0, 42), torch.zeros(1, 1, 41), torch.full((1, 1, 42), float("nan"))):
            raw = deepcopy(valid)
            raw["scores"] = bad_scores
            with self.subTest(shape=bad_scores.shape), self.assertRaises(ValueError):
                teacher_classification_scores(raw, valid)
        bad_head = self.make_head()
        bad_head.reg_max = 16
        with self.assertRaises(ValueError):
            decode_teacher_boxes(valid, bad_head)


class FeatureLoss(unittest.TestCase):
    def example(self, *, requires_grad=False):
        student = torch.tensor([[[[1., 2., 3.]], [[1., 2., 3.]]]], requires_grad=requires_grad)
        teacher = torch.zeros_like(student)
        return student, teacher, torch.tensor([[.25, .5, 1.]]), torch.tensor([[1., .5, .25]]), torch.tensor([[.2, .8, .4]])

    def test_a2_a3_a4_match_hand_calculated_equations(self):
        args = self.example()
        errors, masses, qualities = (1., 4., 9.), (.25, .25, .25), (.2, .8, .4)
        z = sum(masses)
        q = sum(m * quality for m, quality in zip(masses, qualities))
        dm = sum(m * e for m, e in zip(masses, errors)) / (z + 1e-9 / 2)
        fr = sum(m * quality * e for m, quality, e in zip(masses, qualities, errors)) / (z + 1e-9 / 2)
        for variant, expected in (("A2", dm), ("A3", fr), ("A4", q / z * dm)):
            with self.subTest(variant=variant):
                loss, stats = level_loss(*args, variant)
                self.assertAlmostEqual(float(loss), expected, places=6)
                self.assertAlmostEqual(float(stats["Z"]), z, places=7)
                self.assertAlmostEqual(float(stats["Q"]), q, places=7)
                self.assertAlmostEqual(float(stats["rho"]), q / z, places=7)
                torch.testing.assert_close(stats["effective_mass_a3"], stats["effective_mass_a4"], rtol=2e-7, atol=0)

    def test_full_mask_a2_matches_actual_native_loss_sl2(self):
        torch.manual_seed(75)
        student = torch.randn(2, 5, 2, 3)
        teacher = torch.randn_like(student)
        scores = torch.rand(2, 6)
        actual, _ = level_loss(student, teacher, scores, torch.ones_like(scores), torch.ones_like(scores), "A2")
        native = DistillationModel.loss_sl2(None, student, teacher, 0, (scores[:, None],))
        torch.testing.assert_close(actual, native, rtol=2e-7, atol=1e-7)

    def test_reduction_is_per_level_over_entire_batch(self):
        student = torch.tensor([[[[1.]]], [[[3.]]]])
        teacher = torch.zeros_like(student)
        scores, mask, quality = torch.tensor([[1.], [.1]]), torch.ones(2, 1), torch.ones(2, 1)
        actual, _ = level_loss(student, teacher, scores, mask, quality, "A2")
        self.assertAlmostEqual(float(actual), (1. + .1 * 9.) / 1.1, places=6)
        self.assertNotAlmostEqual(float(actual), (1. + 9.) / 2, places=4)

    def test_delta_is_native_epsilon_divided_by_channel_count_and_rho_has_no_delta(self):
        channels = 4
        delta = 1e-9 / channels
        student = torch.full((1, channels, 1, 1), 2.)
        teacher = torch.zeros_like(student)
        scores, mask, quality = torch.tensor([[delta]]), torch.ones(1, 1), torch.tensor([[.25]])
        a2, stats2 = level_loss(student, teacher, scores, mask, quality, "A2")
        a3, stats3 = level_loss(student, teacher, scores, mask, quality, "A3")
        a4, stats4 = level_loss(student, teacher, scores, mask, quality, "A4")
        self.assertAlmostEqual(float(stats2["delta"]), delta, delta=1e-17)
        self.assertAlmostEqual(float(a2), 2., places=6)
        self.assertAlmostEqual(float(a3), .5, places=6)
        self.assertAlmostEqual(float(a4), .5, places=6)
        self.assertAlmostEqual(float(stats4["rho"]), .25, places=7)
        torch.testing.assert_close(stats3["effective_mass"], stats4["effective_mass"], rtol=2e-7, atol=0)

    def test_a3_a4_equal_effective_mass_but_different_gradients(self):
        gradients, stats = [], []
        for variant in ("A3", "A4"):
            args = self.example(requires_grad=True)
            loss, row = level_loss(*args, variant)
            loss.backward()
            gradients.append(args[0].grad.clone())
            stats.append(row)
        torch.testing.assert_close(stats[0]["effective_mass"], stats[1]["effective_mass"], rtol=2e-7, atol=0)
        self.assertFalse(torch.allclose(gradients[0], gradients[1]))
        # In A3/A4 the ratio of gradients at p is q_p/rho, with identical denominator.
        ratio = self.example()[4] / stats[1]["rho"]
        torch.testing.assert_close(gradients[0], gradients[1] * ratio[:, None, None], rtol=2e-6, atol=1e-7)

    def test_quality_uniform_scaling_is_not_cancelled_by_normalization(self):
        student, teacher, scores, mask, quality = self.example()
        base, _ = level_loss(student, teacher, scores, mask, quality, "A3")
        scaled, _ = level_loss(student, teacher, scores, mask, quality * .125, "A3")
        torch.testing.assert_close(scaled, base * .125, rtol=1e-7, atol=0)

    def test_no_gt_or_zero_score_returns_graph_connected_zero(self):
        for variant in ("A2", "A3", "A4"):
            for empty_kind in ("mask", "score"):
                with self.subTest(variant=variant, kind=empty_kind):
                    student, teacher, scores, mask, quality = self.example(requires_grad=True)
                    if empty_kind == "mask":
                        mask.zero_()
                    else:
                        scores.zero_()
                    loss, stats = level_loss(student, teacher, scores, mask, quality, variant)
                    self.assertEqual(float(loss.detach()), 0.)
                    self.assertTrue(loss.requires_grad)
                    loss.backward()
                    self.assertIsNotNone(student.grad)
                    self.assertTrue(bool((student.grad == 0).all()))
                    self.assertEqual(float(stats["rho"]), 0.)
                    self.assertEqual(float(stats["effective_mass"]), 0.)

    def test_all_teacher_quantities_detached_while_student_and_projector_receive_gradients(self):
        torch.manual_seed(123)
        student = torch.randn(1, 3, 2, 2, requires_grad=True)
        projector = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.ReLU(), torch.nn.Conv2d(4, 4, 1))
        teacher = torch.randn(1, 4, 2, 2, requires_grad=True)
        scores = torch.full((1, 4), .7, requires_grad=True)
        mask = torch.full((1, 4), .8, requires_grad=True)
        quality = torch.full((1, 4), .6, requires_grad=True)
        for variant in ("A2", "A3", "A4"):
            student.grad = None
            projector.zero_grad(set_to_none=True)
            loss, stats = level_loss(projector(student), teacher, scores, mask, quality, variant)
            loss.backward()
            self.assertGreater(float(student.grad.abs().sum()), 0.)
            self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in projector.parameters()))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in projector.parameters()), 0.)
            self.assertTrue(all(t.grad is None for t in (teacher, scores, mask, quality)))
            self.assertTrue(all(not v.requires_grad for v in stats.values() if isinstance(v, torch.Tensor)))

    def test_fp16_input_square_is_accumulated_in_fp32_without_overflow(self):
        student = torch.full((1, 2, 1, 1), 300., dtype=torch.float16, requires_grad=True)
        teacher = torch.full_like(student, -300.)
        weights = torch.ones(1, 1, dtype=torch.float16)
        loss, _ = level_loss(student, teacher, weights, weights, weights, "A3")
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(float(loss.detach()), 360000.)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(student.grad).all()))
        torch.testing.assert_close(student.grad, torch.full_like(student, 600.), rtol=0, atol=0)

    def test_cpu_autocast_bfloat16_preserves_fp32_loss_and_gradients(self):
        torch.manual_seed(91)
        projector = torch.nn.Conv2d(2, 3, 1)
        student = torch.randn(1, 2, 2, 2, requires_grad=True)
        teacher = torch.randn(1, 3, 2, 2)
        weights = torch.ones(1, 4)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            projected = projector(student)
            loss, stats = level_loss(projected, teacher, weights, weights, weights * .5, "A3")
        self.assertEqual(projected.dtype, torch.bfloat16)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(stats["Z"].dtype, torch.float32)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(student.grad).all()))
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in projector.parameters()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_autocast_fp16_gradscaler_synthetic_optimizer_step(self):
        torch.manual_seed(92)
        projector = torch.nn.Conv2d(2, 3, 1).cuda()
        student = torch.randn(1, 2, 2, 2, device="cuda", requires_grad=True)
        teacher = torch.randn(1, 3, 2, 2, device="cuda", requires_grad=True)
        weights = torch.ones(1, 4, device="cuda")
        optimizer = torch.optim.SGD(projector.parameters(), lr=.01)
        scaler = torch.amp.GradScaler("cuda", init_scale=8.)
        before = projector.weight.detach().clone()
        with torch.autocast("cuda", dtype=torch.float16):
            projected = projector(student)
            loss, _ = level_loss(projected, teacher, weights, weights, weights * .5, "A3")
        self.assertEqual(projected.dtype, torch.float16)
        self.assertEqual(loss.dtype, torch.float32)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        self.assertTrue(bool(torch.isfinite(student.grad).all()))
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in projector.parameters()))
        self.assertIsNone(teacher.grad)
        scaler.step(optimizer)
        scaler.update()
        self.assertFalse(torch.equal(projector.weight, before))
        self.assertEqual(scaler.get_scale(), 8.)

    def test_nonfinite_or_out_of_range_values_and_bad_shapes_rejected(self):
        for index in range(5):
            for value in (float("nan"), float("inf")):
                args = list(self.example())
                args[index].view(-1)[0] = value
                with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                    level_loss(*args, "A3")
        for index in (2, 3, 4):
            for value in (-.1, 1.1):
                args = list(self.example())
                args[index].view(-1)[0] = value
                with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                    level_loss(*args, "A3")
        args = list(self.example())
        args[2] = torch.ones(1, 2)
        with self.assertRaises(ValueError):
            level_loss(*args, "A3")
        with self.assertRaises(ValueError):
            level_loss(*self.example(), "A1")

    def test_finite_inputs_that_overflow_fp32_arithmetic_are_rejected(self):
        # Finite input validation alone must not let an overflowing squared
        # error or a float64->float32 teacher conversion pass silently.
        args = list(self.example())
        args[0].fill_(1e30)
        args[3].zero_()  # Even an empty mask must not hide NaN/Inf arithmetic.
        with self.assertRaises(ValueError):
            level_loss(*args, "A3")
        args = list(self.example())
        args[1] = torch.full(args[1].shape, 1e300, dtype=torch.float64)
        with self.assertRaises(ValueError):
            level_loss(*args, "A3")


if __name__ == "__main__":
    unittest.main()
