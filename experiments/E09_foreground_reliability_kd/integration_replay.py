"""Replay archived Train augmentation through repaired losses, without optimizer updates."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    parser.parse_args()
    import integration_run as setup
    import torch
    from ultralytics.utils import YAML
    from frkd.functional import decode_teacher_boxes, prepare_gt, foreground_weights, teacher_classification_scores
    from integration_diagnostics import analyze_teacher_batch

    here = setup.HERE
    source = here / "runs/failure_diagnostics_20261027T081514Z"
    output = here / "runs" / datetime.now(timezone.utc).strftime("geometry_replay_%Y%m%dT%H%M%SZ")
    output.mkdir(exist_ok=False)
    archive = torch.load(source / "reconstructed_batch.pt", map_location="cpu", weights_only=False)
    old = json.loads((source / "failure_diagnostics.json").read_text())
    assert setup.sha(source / "reconstructed_batch.pt") == old["artifacts"]["reconstructed_batch.pt"]
    torch.set_num_threads(4)
    manifest = json.loads((here / "train_subset_manifest.json").read_text())
    config = YAML.load(here / "integration_config.yaml")["native_setup"]
    result = {"status": "running", "scope": "archived real Train batch; complete unscaled backward, zero optimizer steps",
              "output": str(output.relative_to(here)), "archive_sha256": setup.sha(source / "reconstructed_batch.pt"),
              "formal_training_started": False, "val_test_metrics_run": False, "variants": {}}
    setup.dump(output / "result.json", result)
    for variant in ("A2", "A3", "A4"):
        amp = {}
        with patch("ultralytics.engine.trainer.check_amp", side_effect=setup.local_amp_checker(amp, manifest, output / (variant+"_AMP.json"))), \
             patch("ultralytics.data.utils.check_font", return_value=None):
            trainer = setup.FRKDTrainer(overrides={**config,"project":str(output),"name":variant},variant=variant)
            trainer._setup_train()
        trainer.epoch = 0
        trainer._model_train()
        model = trainer.model
        initial = {"student":setup.state_hash(model.student_model),"teacher":setup.state_hash(model.teacher_model),
                   "projector":setup.state_hash(model.projector)}
        expected = json.loads((here / "runs/integration_20261027T075437Z/A2/initialization.json").read_text())
        assert initial == expected
        batch = {key:value.to(trainer.device) if torch.is_tensor(value) else value for key,value in archive["normalized_batch"].items()}
        setup.persist_before_forward(output / variant,0,batch,batch)
        captured = {}
        handle = model.teacher_model.model[-1].register_forward_hook(lambda m,a,out:captured.update(raw=out))
        head = model.teacher_model.model[-1]
        with torch.no_grad():
            teacher_output = model.teacher_model(batch["img"])
            many = model.decouple_outputs(teacher_output,branch="one2many")
            fp32 = decode_teacher_boxes(many,head).cpu()
        fp32_difference = float((fp32-archive["unmodified_decoded_xyxy_by_mode"]["fp32"]).abs().max())
        assert fp32_difference == 0, "Teacher FP32 decoding changed relative to saved real counterexample"
        model._teacher_feats.clear();model._student_feats.clear()
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):
            losses,items = model(batch)
        many = model.decouple_outputs(captured["raw"],branch="one2many")
        one = model.decouple_outputs(captured["raw"],branch="one2one")
        decoded = decode_teacher_boxes(many,head)
        difference = float((decoded.cpu()-archive["unmodified_decoded_xyxy_by_mode"]["amp_fp16"]).abs().max())
        assert difference == 0, "Teacher AMP decoding changed relative to saved real counterexample"
        pos = 6400+1600+386
        raw_ltrb = many["boxes"][6,:,pos].detach().float().cpu().tolist()
        original_box = decoded[6,pos].detach().cpu().tolist()
        assert original_box[2] < original_box[0]
        masks = foreground_weights(prepare_gt(batch),(20,20),32,decoded[:,8000:])[0]
        assert float(masks[6,386]) == 0
        diagnostic = analyze_teacher_batch(batch,captured["raw"],head)
        for row in diagnostic["levels"]:
            assert row["batch"]["teacher_geometry"]["invalid_geometry_supported_nonzero_q_positions"] == 0
        assert bool(torch.isfinite(losses).all())
        losses.sum().backward()
        student_grad = setup.tensor_norm(p.grad for p in model.student_model.parameters())
        projector_grad = setup.tensor_norm(p.grad for p in model.projector.parameters())
        assert student_grad>0 and projector_grad>0
        assert all(p.grad is None and not p.requires_grad for p in model.teacher_model.parameters())
        assert setup.state_hash(model.teacher_model)==initial["teacher"]
        stats = [{key:float(value) if torch.is_tensor(value) else value for key,value in row.items() if not isinstance(value,dict)}
                 for row in model.last_frkd_stats]
        for row in stats:
            if row["effective_mass_a3"] is not None:
                assert abs(row["effective_mass_a3"]-row["effective_mass_a4"]) <= 3e-6
        result["variants"][variant] = {"passed":True,"initial":initial,
            "teacher_fp32_decoded_max_abs_difference":fp32_difference,"teacher_AMP_decoded_max_abs_difference":difference,
            "P5_position_386":{"image_index":6,"raw_ltrb":raw_ltrb,"unmodified_xyxy":original_box,"M":0},
            "loss_vector_batch_scaled":losses.detach().cpu().tolist(),"loss_items":{k:float(v) for k,v in items.items()},
            "student_gradient_norm":student_grad,"projector_gradient_norm":projector_grad,
            "teacher_parameters_BN_unchanged":True,"teacher_all_grad_none":True,
            "backward_calls":1,"optimizer_updates":0,"levels":stats,"diagnostics":diagnostic}
        setup.dump(output / "result.json",result)
        print("replay",variant,"passed",student_grad,projector_grad,flush=True)
        handle.remove()
        for loader in (trainer.train_loader,trainer.test_loader):
            if hasattr(loader,"close"):loader.close()
        del trainer,model,losses,batch,captured,many,one,decoded
        torch.cuda.empty_cache()
    result["status"]="passed"
    setup.dump(output/"result.json",result)
    setup.dump(here/"integration_replay_results.json",result)
    print(json.dumps({"status":"passed","output":str(output)}),flush=True)


if __name__ == "__main__":
    main()
