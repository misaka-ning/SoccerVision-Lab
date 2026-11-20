"""Geometry-contract regressions, including the archived Train-only failure.

No model/dataset/optimizer is constructed here. The scalar oracle never calls
production geometry helpers. Real inputs are read only from the existing E09
081514 reconstruction archive; no original image, label, Val or Test is opened.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from frkd.functional import decode_teacher_boxes, foreground_weights, level_loss, prepare_gt

HERE = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = HERE / "runs/failure_diagnostics_20261027T081514Z"


def independent_iou(prediction, target):
    # Invalid teacher geometry is rejected as knowledge, never sorted/repaired.
    if prediction[2] <= prediction[0] or prediction[3] <= prediction[1]:
        return 0.0
    iw = max(0., min(prediction[2], target[2]) - max(prediction[0], target[0]))
    ih = max(0., min(prediction[3], target[3]) - max(prediction[1], target[1]))
    intersection = iw * ih
    pa = (prediction[2] - prediction[0]) * (prediction[3] - prediction[1])
    ga = (target[2] - target[0]) * (target[3] - target[1])
    return intersection / (pa + ga - intersection)


def independent_geometry(targets_by_image, hw, stride, predictions):
    """Plain Python rectangle intersections; no torch vectorization or core reuse."""
    rows_m, rows_q = [], []
    for targets, predicted in zip(targets_by_image, predictions):
        row_m, row_q = [], []
        for y in range(hw[0]):
            for x in range(hw[1]):
                cell = (x * stride, y * stride, (x + 1) * stride, (y + 1) * stride)
                covers = [max(0., min(g[2], cell[2]) - max(g[0], cell[0])) *
                          max(0., min(g[3], cell[3]) - max(g[1], cell[1])) / stride**2 for g in targets]
                supported = [g for g, cover in zip(targets, covers) if cover > 0]
                p = predicted[y * hw[1] + x]
                row_m.append(max(covers, default=0.))
                row_q.append(max((independent_iou(p, g) for g in supported), default=0.))
        rows_m.append(row_m)
        rows_q.append(row_q)
    return torch.tensor(rows_m, dtype=torch.float32), torch.tensor(rows_q, dtype=torch.float32)


def one_level_raw(hw=(1, 1), stride=8.):
    h, w = hw
    raw = {"boxes": torch.ones(1, 4, h*w), "scores": torch.zeros(1, 1, h*w),
           "feats": [torch.zeros(1, 1, h, w)]}
    head = SimpleNamespace(reg_max=1, nl=1, nc=1, stride=torch.tensor([stride]))
    return raw, head


class FiniteTeacherGeometry(unittest.TestCase):
    def test_finite_reversed_decode_preserves_original_coordinates(self):
        raw, head = one_level_raw()
        raw["boxes"][0, :, 0] = torch.tensor([-.75, .25, .25, .5])
        before = raw["boxes"].clone()
        decoded = decode_teacher_boxes(raw, head)
        # Anchor (4,4): width=(l+r)*8=-4, not abs(width), swap or clipping.
        torch.testing.assert_close(decoded, torch.tensor([[[10., 2., 6., 8.]]]), rtol=0, atol=0)
        self.assertTrue(torch.equal(raw["boxes"], before))
        self.assertFalse(decoded.requires_grad)

    def test_negative_individual_distance_with_positive_width_remains_valid(self):
        raw, head = one_level_raw()
        raw["boxes"][0, :, 0] = torch.tensor([-.25, .25, 1., 2.])
        decoded = decode_teacher_boxes(raw, head)
        torch.testing.assert_close(decoded, torch.tensor([[[6., 2., 12., 20.]]]), rtol=0, atol=0)
        gt = (torch.tensor([[6., 2., 8., 8.]]),)
        mask, q = foreground_weights(gt, (1, 1), 8., decoded)
        self.assertAlmostEqual(float(mask), 12/64, places=7)
        self.assertAlmostEqual(float(q), 1/9, places=7)

    def test_reversed_outside_gt_support_cannot_change_loss_or_gradients(self):
        gt = (torch.tensor([[0., 0., 8., 8.]]),)
        benign = torch.tensor([[[0., 0., 8., 8.], [8., 0., 16., 8.]]])
        reversed_bg = benign.clone()
        reversed_bg[0, 1] = torch.tensor([14., 0., 10., 8.])
        actual = foreground_weights(gt, (1, 2), 8., reversed_bg)
        reference = foreground_weights(gt, (1, 2), 8., benign)
        for a, b in zip(actual, reference):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for variant in ("A2", "A3", "A4"):
            values, gradients = [], []
            for mask, q in (actual, reference):
                student = torch.tensor([[[[2., 9.]]]], requires_grad=True)
                loss, _ = level_loss(student, torch.zeros_like(student), torch.tensor([[.5, 1.]]), mask, q, variant)
                loss.backward()
                values.append(loss.detach()); gradients.append(student.grad.clone())
            torch.testing.assert_close(values[0], values[1], rtol=0, atol=0)
            torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)

    def test_reversed_supported_prediction_has_zero_quality_but_retains_M_and_Z(self):
        gt = (torch.tensor([[0., 0., 8., 8.]]),)
        mask, q = foreground_weights(gt, (1, 1), 8., torch.tensor([[[6., 0., 2., 8.]]]))
        self.assertEqual(float(mask), 1.)
        self.assertEqual(float(q), 0.)
        for variant in ("A2", "A3", "A4"):
            s = torch.full((1, 2, 1, 1), 2., requires_grad=True)
            loss, stats = level_loss(s, torch.zeros_like(s), torch.tensor([[.75]]), mask, q, variant)
            self.assertEqual(float(stats["Z"]), .75)
            self.assertEqual(float(stats["mask_mass"]), 1.)
            self.assertAlmostEqual(float(loss.detach()), 4. if variant == "A2" else 0., places=6)
            loss.backward()
            self.assertIsNotNone(s.grad)
            self.assertTrue(bool(torch.isfinite(s.grad).all()))

    def test_both_reversed_axes_do_not_produce_positive_area_quality(self):
        gt = (torch.tensor([[0., 0., 8., 8.]]),)
        mask, q = foreground_weights(gt, (1, 1), 8., torch.tensor([[[6., 6., 2., 2.]]]))
        self.assertEqual(float(mask), 1.)
        self.assertEqual(float(q), 0.)

    def test_zero_area_prediction_stays_zero_quality_without_changing_support(self):
        gt = (torch.tensor([[0., 0., 8., 8.]]),)
        for p in ([4., 0., 4., 8.], [0., 4., 8., 4.], [4., 4., 4., 4.]):
            with self.subTest(prediction=p):
                mask, q = foreground_weights(gt, (1, 1), 8., torch.tensor([[p]]))
                self.assertEqual(float(mask), 1.)
                self.assertEqual(float(q), 0.)

    def test_overlap_uses_max_support_and_validity_does_not_remove_objects(self):
        gt = (torch.tensor([[0., 0., 6., 8.], [2., 0., 8., 8.]]),)
        bad = torch.tensor([[[7., 0., 1., 8.]]])
        mask, q = foreground_weights(gt, (1, 1), 8., bad)
        expected_m, expected_q = independent_geometry([gt[0].tolist()], (1, 1), 8., bad.tolist())
        torch.testing.assert_close(mask, expected_m, rtol=0, atol=0)
        torch.testing.assert_close(q, expected_q, rtol=0, atol=0)
        self.assertEqual(float(mask), .75)

    def test_nonfinite_boxes_still_fail_inside_or_outside_support(self):
        gt = (torch.tensor([[0., 0., 8., 8.]]),)
        for position in (0, 1):
            for value in (float("nan"), float("inf"), -float("inf")):
                decoded = torch.tensor([[[0., 0., 8., 8.], [8., 0., 16., 8.]]])
                decoded[0, position, 0] = value
                with self.subTest(position=position, value=value), self.assertRaises(ValueError):
                    foreground_weights(gt, (1, 2), 8., decoded)
                raw, head = one_level_raw((1, 2))
                raw["boxes"][0, 0, position] = value
                with self.assertRaises(ValueError):
                    decode_teacher_boxes(raw, head)

    def test_stride_flatten_count_and_level_plane_mismatches_still_fail(self):
        for stride in (0., -8., float("inf")):
            raw, head = one_level_raw()
            head.stride[0] = stride
            with self.subTest(stride=stride), self.assertRaises(ValueError):
                decode_teacher_boxes(raw, head)
        raw, head = one_level_raw()
        raw["boxes"] = torch.ones(1, 4, 2)
        with self.assertRaises(ValueError):
            decode_teacher_boxes(raw, head)
        raw = {"boxes": torch.ones(1, 4, 3), "scores": torch.zeros(1, 1, 3),
               "feats": [torch.zeros(1, 1, 1, 2), torch.zeros(1, 1, 1, 1)]}
        head = SimpleNamespace(reg_max=1, nl=2, nc=1, stride=torch.tensor([8., 16.]))
        with self.assertRaises(ValueError):
            decode_teacher_boxes(raw, head)

    def test_mask_only_path_and_A2_work_without_quality(self):
        gt = (torch.tensor([[0., 0., 8., 8.]]), torch.empty(0, 4))
        mask, q = foreground_weights(gt, (1, 2), 8., None)
        self.assertIsNone(q)
        torch.testing.assert_close(mask, torch.tensor([[1., 0.], [0., 0.]]), rtol=0, atol=0)
        s = torch.tensor([[[[2., 3.]]], [[[4., 5.]]]], requires_grad=True)
        loss, stats = level_loss(s, torch.zeros_like(s), torch.ones(2, 2), mask, None, "A2")
        self.assertAlmostEqual(float(loss.detach()), 4., places=6)
        for key in ("Q", "quality_mass", "rho", "effective_mass_a3", "effective_mass_a4"):
            self.assertIsNone(stats[key], key)
        loss.backward()
        torch.testing.assert_close(s.grad, torch.tensor([[[[4., 0.]]], [[[0., 0.]]]]), rtol=1e-6, atol=0)
        for variant in ("A3", "A4"):
            with self.assertRaises(ValueError):
                level_loss(s, torch.zeros_like(s), torch.ones(2, 2), mask, None, variant)

    def test_invalid_q_zeroing_preserves_A3_A4_mass_and_exact_scalar_control(self):
        gt = (torch.tensor([[0., 0., 16., 8.]]),)
        predictions = torch.tensor([[[6., 0., 2., 8.], [0., 0., 16., 8.]]])
        mask, q = foreground_weights(gt, (1, 2), 8., predictions)
        torch.testing.assert_close(mask, torch.ones(1, 2), rtol=0, atol=0)
        torch.testing.assert_close(q, torch.tensor([[0., 1.]]), rtol=0, atol=0)
        # Z=.25+.75=1, Q=.75: invalid location remains in Z, not in Q.
        results = {}
        for variant in ("A2", "A3", "A4"):
            s = torch.tensor([[[[1., 3.]], [[1., 3.]]]], requires_grad=True)
            loss, stats = level_loss(s, torch.zeros_like(s), torch.tensor([[.25, .75]]), mask, q, variant)
            loss.backward()
            results[variant] = (loss.detach(), stats, s.grad.clone())
            self.assertEqual(float(stats["Z"]), 1.)
        self.assertAlmostEqual(float(results["A3"][1]["rho"]), .75, places=7)
        torch.testing.assert_close(results["A3"][1]["effective_mass"], results["A4"][1]["effective_mass"], rtol=1e-7, atol=0)
        torch.testing.assert_close(results["A4"][0], results["A2"][0]*.75, rtol=1e-7, atol=0)
        self.assertEqual(float(results["A3"][2][..., 0].abs().sum()), 0.)
        self.assertGreater(float(results["A4"][2][..., 0].abs().sum()), 0.)

    def test_empty_gt_with_reversed_predictions_returns_graph_connected_zero(self):
        gt = (torch.empty(0, 4),)
        for variant in ("A2", "A3", "A4"):
            mask, q = foreground_weights(gt, (1, 1), 8.,
                                         None if variant == "A2" else torch.tensor([[[8., 8., 0., 0.]]]))
            s = torch.full((1, 2, 1, 1), 2., requires_grad=True)
            loss, stats = level_loss(s, torch.zeros_like(s), torch.ones(1, 1), mask, q, variant)
            self.assertEqual(float(loss.detach()), 0.)
            self.assertTrue(loss.requires_grad)
            self.assertEqual(float(stats["Z"]), 0.)
            loss.backward()
            self.assertIsNotNone(s.grad)
            self.assertTrue(bool((s.grad == 0).all()))

    def test_geometry_counters_distinguish_unsupported_supported_and_zero_area(self):
        gt = (torch.tensor([[0., 0., 16., 8.]]),)
        pred = torch.tensor([[[6., 0., 2., 8.], [8., 4., 16., 4.], [22., 0., 18., 8.]]])
        mask, q, stats = foreground_weights(gt, (1, 3), 8., pred, return_stats=True)
        torch.testing.assert_close(mask, torch.tensor([[1., 1., 0.]]), rtol=0, atol=0)
        self.assertTrue(bool((q == 0).all()))
        self.assertTrue(stats["geometry_computed"])
        self.assertEqual(int(stats["invalid_geometry_positions"]), 2)
        self.assertEqual(int(stats["invalid_geometry_supported_positions"]), 1)
        self.assertEqual(float(stats["invalid_geometry_supported_Msum"]), 1.)
        self.assertEqual(int(stats["zero_area_geometry_positions"]), 1)
        torch.testing.assert_close(stats["invalid_geometry_mask"], torch.tensor([[True, False, True]]))
        _, none, unmeasured = foreground_weights(gt, (1, 3), 8., None, return_stats=True)
        self.assertIsNone(none)
        self.assertFalse(unmeasured["geometry_computed"])
        self.assertIsNone(unmeasured["invalid_geometry_positions"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_fp16_invalid_geometry_and_quality_weighted_backward(self):
        gt = (torch.tensor([[0., 0., 16., 8.]], device="cuda"),)
        pred = torch.tensor([[[6., 0., 2., 8.], [0., 0., 16., 8.]]], device="cuda", dtype=torch.float16)
        for variant in ("A3", "A4"):
            source = torch.tensor([[[[1., 3.]]]], device="cuda", requires_grad=True)
            projector = torch.nn.Conv2d(1, 2, 1, bias=False).cuda()
            with torch.no_grad():
                projector.weight.fill_(1.)
            with torch.autocast("cuda", dtype=torch.float16):
                mask, q = foreground_weights(gt, (1, 2), 8., pred)
                projected = projector(source)
                loss, stats = level_loss(projected, torch.zeros_like(projected),
                                         torch.tensor([[.25, .75]], device="cuda"), mask, q, variant)
            self.assertEqual(loss.dtype, torch.float32)
            self.assertEqual(mask.dtype, torch.float32)
            self.assertEqual(float(stats["Z"]), 1.)
            self.assertAlmostEqual(float(stats["effective_mass"]), .75, places=7)
            loss.backward()
            self.assertTrue(bool(torch.isfinite(source.grad).all()))
            self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all())
                                for p in projector.parameters()))


class ArchivedTrainFailure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        report_path = ARCHIVE_DIR / "failure_diagnostics.json"
        cls.report = json.loads(report_path.read_text(encoding="utf-8"))
        archive_path = ARCHIVE_DIR / "reconstructed_batch.pt"
        expected = cls.report["artifacts"][archive_path.name]
        if hashlib.sha256(archive_path.read_bytes()).hexdigest() != expected:
            raise AssertionError("Historical Train-only reconstruction archive SHA changed")
        cls.archive = torch.load(archive_path, map_location="cpu", weights_only=False)
        if cls.archive["kind"] != "Train_only_reconstructed_augmented_batch_not_model_weights":
            raise AssertionError("A dataset/model checkpoint cannot replace this Train-only tensor fixture")

    def test_archived_pixel_GT_comes_from_saved_augmented_batch(self):
        # The archive is already loaded; any original-label open would fail.
        with patch("builtins.open", side_effect=AssertionError("Never read original labels")):
            actual = prepare_gt(self.archive["normalized_batch"])
        self.assertEqual(sum(len(t) for t in actual), 18)
        for converted, saved in zip(actual, self.archive["pixel_gt"]):
            torch.testing.assert_close(converted, saved, rtol=0, atol=0)

    def test_archived_P5_position386_matches_raw_oracle_without_repair(self):
        for mode in ("fp32", "amp_fp16"):
            level = self.report["modes"][mode]["levels"][2]
            sample = level["images"][6]["examples"][0]
            self.assertEqual(sample["position"], 386)
            raw, head = one_level_raw((20, 20), 32.)
            raw["boxes"][0, :, 386] = torch.tensor(sample["raw_ltrb"])
            decoded = decode_teacher_boxes(raw, head)[0, 386]
            l, t, r, b = sample["raw_ltrb"]
            expected = torch.tensor([208-32*l, 624-32*t, 208+32*r, 624+32*b])
            torch.testing.assert_close(decoded, expected, rtol=0, atol=0)
            torch.testing.assert_close(decoded, torch.tensor(sample["unmodified_pixel_xyxy"]), rtol=0, atol=0)
            self.assertLess(float(decoded[2]-decoded[0]), 0.)
            archived = self.archive["unmodified_decoded_xyxy_by_mode"][mode][6, 8000+386]
            torch.testing.assert_close(decoded, archived, rtol=0, atol=0)

    def test_archived_full_dense_geometry_matches_independent_loop_on_all_levels(self):
        gt = self.archive["pixel_gt"]
        for mode in ("fp32", "amp_fp16"):
            decoded = self.archive["unmodified_decoded_xyxy_by_mode"][mode]
            parts = decoded.split((6400, 1600, 400), dim=1)
            for index, (pred, hw, stride) in enumerate(zip(parts, ((80, 80), (40, 40), (20, 20)), (8., 16., 32.))):
                with self.subTest(mode=mode, level=index+3):
                    m, q = foreground_weights(gt, hw, stride, pred)
                    oracle_m, oracle_q = independent_geometry([g.tolist() for g in gt], hw, stride, pred.tolist())
                    torch.testing.assert_close(m, oracle_m, rtol=2e-6, atol=1e-7)
                    torch.testing.assert_close(q, oracle_q, rtol=3e-6, atol=1e-7)
                    torch.testing.assert_close(m, self.archive["M_by_mode"][mode][index], rtol=0, atol=0)
                    if index == 2:
                        self.assertEqual(float(m[6, 386]), 0.)
                        self.assertEqual(float(q[6, 386]), 0.)


if __name__ == "__main__":
    unittest.main()
