"""Trainer hand-off tests with mocks only: no dataset, run setup, GPU or training."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.distill_model import DistillationModel

from frkd.trainer import FRKDTrainer


class StubStudent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.stride = torch.tensor([8., 16., 32.])
        self.yaml = {"nc": 1}


class StubWrapper(DistillationModel):
    """Only the native-wrapper identity matters here; no actual model is constructed."""

    def __init__(self, teacher_model, student_model, *, variant):
        torch.nn.Module.__init__(self)
        self.teacher_model = teacher_model
        self.student_model = student_model
        self.frkd_variant = variant


def trainer_stub(**overrides):
    trainer = FRKDTrainer.__new__(FRKDTrainer)
    defaults = dict(resume=False, distill_model="teacher.pt", compile=False, quantize=None,
                    device="cpu", pretrained=True, imgsz=64)
    defaults.update(overrides)
    trainer.args = SimpleNamespace(**defaults)
    trainer.resume = False
    trainer.frkd_variant = "A3"
    trainer.data = {"nc": 1, "names": {0: "football"}}
    trainer.world_size = 0
    trainer.model = StubStudent()
    return trainer


class TrainerHandoff(unittest.TestCase):
    def test_constructor_keeps_variant_outside_native_config(self):
        with patch("frkd.trainer.verify_library_contract") as contract, \
                patch.object(DetectionTrainer, "__init__", return_value=None) as native:
            trainer = FRKDTrainer(overrides={"model": "student.pt"}, variant="A4")
        self.assertEqual(trainer.frkd_variant, "A4")
        contract.assert_called_once()
        self.assertEqual(native.call_args.kwargs["overrides"], {"model": "student.pt"})
        self.assertNotIn("variant", native.call_args.kwargs)

    def test_invalid_variant_fails_before_native_constructor(self):
        with patch.object(DetectionTrainer, "__init__", return_value=None) as native:
            with self.assertRaisesRegex(ValueError, "variant"):
                FRKDTrainer(variant="native")
        native.assert_not_called()

    def test_resume_rejected_before_dataset_or_run_initialization(self):
        for resume in (True, "/does/not/exist/checkpoint.pt"):
            with self.subTest(resume=resume), \
                    patch("frkd.trainer.verify_library_contract"), \
                    patch.object(DetectionTrainer, "get_dataset") as dataset:
                with self.assertRaisesRegex(NotImplementedError, "resume"):
                    FRKDTrainer(overrides={"resume": resume, "distill_model": "teacher.pt"}, variant="A3")
                dataset.assert_not_called()

    def test_unsupported_modes_fail_closed(self):
        cases = ({"compile": True}, {"quantize": 8}, {"device": "0,1"}, {"device": [0, 1]})
        for options in cases:
            with self.subTest(options=options), self.assertRaises(NotImplementedError):
                trainer_stub(**options).check_resume({})
        with self.assertRaisesRegex(ValueError, "teacher"):
            trainer_stub(distill_model=None).check_resume({})

    def test_new_run_check_resume_preserves_native_false_state(self):
        trainer = trainer_stub()
        trainer.check_resume({})
        self.assertIs(trainer.resume, False)

    def test_wrap_happens_after_native_attributes_and_imgsz_alignment(self):
        trainer = trainer_stub(imgsz=65)
        student = trainer.model
        with patch("frkd.trainer.ForegroundReliabilityDistillationModel", side_effect=StubWrapper):
            trainer.set_model_attributes()
        self.assertIsInstance(trainer.model, DistillationModel)
        self.assertIs(trainer.model.student_model, student)
        self.assertEqual(trainer.model.frkd_variant, "A3")
        self.assertEqual(student.nc, 1)
        self.assertEqual(student.names, {0: "football"})
        self.assertIs(student.args, trainer.args)
        self.assertEqual(student.args.imgsz, 96)
        # This is the exact type guard used by _setup_train's native KD branch.
        self.assertFalse(trainer.args.distill_model is not None and
                         not isinstance(trainer.model, DistillationModel))

    def test_plain_in_memory_student_is_not_reloaded(self):
        trainer = trainer_stub()
        student = trainer.model
        with patch("frkd.trainer.load_checkpoint") as load:
            self.assertIsNone(trainer.setup_model())
        self.assertIs(trainer.model, student)
        load.assert_not_called()

    def test_wrapped_in_memory_student_is_rejected(self):
        trainer = trainer_stub()
        trainer.model = StubWrapper(None, trainer.model, variant="A3")
        with self.assertRaisesRegex(ValueError, "ordinary student"):
            trainer.setup_model()
        with self.assertRaisesRegex(ValueError, "already wrapped"):
            trainer.set_model_attributes()

    def test_plain_checkpoint_uses_native_student_factory(self):
        trainer = trainer_stub()
        trainer.model = "student.pt"
        weights, ckpt, result = StubStudent(), {"epoch": 4}, StubStudent()
        trainer.get_model = Mock(return_value=result)
        with patch("frkd.trainer.load_checkpoint", return_value=(weights, ckpt)):
            self.assertIs(trainer.setup_model(), ckpt)
        self.assertIs(trainer.model, result)
        self.assertEqual(trainer.get_model.call_args.kwargs["cfg"], weights.yaml)
        self.assertIs(trainer.get_model.call_args.kwargs["weights"], weights)

    def test_wrapped_checkpoint_never_reaches_native_rebuilder(self):
        for pretrained in (True, "wrapped.pt"):
            with self.subTest(pretrained=pretrained):
                trainer = trainer_stub(pretrained=pretrained)
                trainer.model = "wrapped.pt" if pretrained is True else "student.yaml"
                wrapped = StubWrapper(None, StubStudent(), variant="A4")
                trainer.get_model = Mock()
                with patch("frkd.trainer.load_checkpoint", return_value=(wrapped, {})):
                    with self.assertRaisesRegex(ValueError, "Distillation"):
                        trainer.setup_model()
                trainer.get_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
