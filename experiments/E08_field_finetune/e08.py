#!/usr/bin/env python3
"""E08: supervised v2 field fine-tuning from the completed E07 best checkpoint."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E05 = ROOT / 'experiments/E05_yolo26n'
DATA_YAML = ROOT / 'datasets/v2/dataset.yaml'
DATA = ROOT / 'datasets/v2/fielddata'
INITIAL = ROOT / 'models_list/E07_warmstart_distillation.pt'
INITIAL_SHA = '59e3f29ff9386bb688ae46704765ca528f15d9c7d7a8366432e723abb76b09c9'
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}

spec = importlib.util.spec_from_file_location('e08_shared_base', E05 / 'e05.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
sha, dump, load, now = base.sha, base.dump, base.load, base.now


def run_path(value=None):
    run = Path(value).expanduser().resolve() if value else Path(load(HERE/'LOCAL_READY.json')['run']).resolve()
    if run.parent != (HERE/'runs').resolve() or not (run/'run_record.json').is_file():
        raise ValueError('run 必须是 E08/runs 下的已准备目录')
    return run


def members(root, split):
    """Enumerate only Train/Val. Test is never scanned or opened."""
    if split not in ('train', 'val'):
        raise ValueError('E08 准备/开发只允许 Train/Val')
    images_dir, labels_dir = root/'images'/split, root/'labels'/split
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise ValueError(f'缺少 images/labels/{split}')
    images = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    labels = sorted(labels_dir.glob('*.txt'))
    if not images or len({p.stem for p in images}) != len(images):
        raise ValueError(f'{split} 为空或存在同名不同扩展名图片')
    label_map = {p.stem:p for p in labels}
    missing = [p.name for p in images if p.stem not in label_map]
    if missing:
        raise ValueError(f'{split} 缺失标注：{missing[:5]}；不把缺失文件当无球')
    return images, labels


def label_boxes(path):
    boxes = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        try:
            row = tuple(map(float, line.split()))
        except ValueError:
            raise ValueError(f'标注不是数值：{path}') from None
        if (len(row) != 5 or not all(math.isfinite(v) for v in row) or row[0] != 0
                or not all(0 <= v <= 1 for v in row[1:]) or min(row[3:]) <= 0):
            raise ValueError(f'非有效单类 YOLO 框：{path}：{line}')
        _, x, y, w, h = row
        if min(x-w/2, y-h/2) < -1e-5 or max(x+w/2, y+h/2) > 1+1e-5:
            raise ValueError(f'框超出图片边界：{path}')
        if row in boxes:
            raise ValueError(f'重复标注框：{path}')
        boxes.append(row)
    return boxes


def dataset_view(run, root=DATA):
    import yaml
    from PIL import Image
    cfg = yaml.safe_load(DATA_YAML.read_text())
    if (Path(cfg['path']).resolve() != root.resolve() or cfg.get('nc') != 1
            or cfg.get('names') != {0:'football'}
            or any(cfg.get(s) != f'images/{s}' for s in ('train','val'))):
        raise ValueError('v2 来源 YAML 的目录、划分或类别与 E08 设计不符')
    hashes, inventory, counts, seen, duplicate_records = {}, {}, {}, {}, []
    for split in ('train','val'):
        images, labels = members(root, split)
        inventory[split] = dict(images=[p.name for p in images], labels=[p.name for p in labels])
        stems = {p.stem for p in images}
        sizes, boxes, empty, duplicates = Counter(), 0, 0, 0
        view = run/'data'
        (view/'images'/split).mkdir(parents=True)
        (view/'labels'/split).mkdir(parents=True)
        for image in images:
            label = root/'labels'/split/(image.stem+'.txt')
            with Image.open(image) as im:
                im.load()
                if min(im.size) < 10 or im.mode != 'RGB':
                    raise ValueError(f'图片过小或不是 RGB：{image}')
                sizes[f'{im.width}x{im.height}'] += 1
            rows = label_boxes(label)
            boxes += len(rows)
            empty += not rows
            digest = sha(image)
            if digest in seen:
                other_split, other_image, other_label_sha = seen[digest]
                if other_split != split:
                    raise ValueError(f'Train/Val 图片内容完全重复：{other_image}、{image}')
                duplicate_records.append(dict(split=split,first=other_image,duplicate=str(image),
                    labels_differ=other_label_sha != sha(label)))
                duplicates += 1
            seen[digest] = (split, str(image), sha(label))
            hashes[str(image)] = digest
            (view/'images'/split/image.name).symlink_to(image)
            (view/'labels'/split/label.name).symlink_to(label)
        # Hash orphan labels too, but do not put them into the training view.
        hashes.update({str(p):sha(p) for p in labels})
        counts[split] = dict(images=len(images), boxes=boxes, no_ball_images=empty,
            image_sizes=dict(sizes), exact_duplicates_within_split=duplicates,
            orphan_labels_not_used=[str(p) for p in labels if p.stem not in stems])
    dump(run/'dataset_inventory.json', inventory)
    dump(run/'train_val_expected_hashes.json', hashes)
    content = dict(path=str(run/'data'), train='images/train', val='images/val', nc=1, names={0:'football'})
    (run/'dataset.train-val.yaml').write_text(yaml.safe_dump(content, sort_keys=False))
    dump(run/'data_audit.json', dict(splits=counts, train_val_exact_duplicates=0,
        within_split_duplicates=duplicate_records,
        duplicate_policy='keep supplied split and all paired samples; report duplicates and label differences',
        test_images_or_labels_opened=False, scene_metadata_available=False,
        human_label_review_status='not_recorded_in_v2',
        no_ball_false_positive_rate_measurable=counts['val']['no_ball_images'] > 0))
    return counts


def verify(run):
    checked = 0
    for name in ('protected_inputs.json','train_val_expected_hashes.json'):
        for path, expected in load(run/name).items():
            if sha(path) != expected:
                raise ValueError(f'冻结输入变化：{path}；审查后另建 run')
            checked += 1
    for split, expected in load(run/'dataset_inventory.json').items():
        images, labels = members(DATA, split)
        if dict(images=[p.name for p in images], labels=[p.name for p in labels]) != expected:
            raise ValueError(f'{split} 成员发生增删；请另建 run')
        for kind, paths in (('images', images), ('labels', [DATA/'labels'/split/(p.stem+'.txt') for p in images])):
            directory = run/'data'/kind/split
            if sorted(p.name for p in directory.iterdir()) != sorted(p.name for p in paths):
                raise ValueError(f'{split} 训练视图成员变化')
            if any(not (directory/p.name).is_symlink() or (directory/p.name).resolve() != p.resolve() for p in paths):
                raise ValueError('训练视图软链接目标变化')
    return dict(utc=now(), checked_files=checked, unchanged=True, test_images_or_labels_opened=False)


def training_config(run):
    import yaml
    config = yaml.safe_load((HERE/'train.template.yaml').read_text())
    config.update(model=str(run/'init.pt'), data=str(run/'dataset.train-val.yaml'), project=str(run))
    return config


def runtime(run):
    # Reuse the pinned runtime and the existing local AMP probe asset; no downloads.
    return base.runtime(run)


def library_files():
    import ultralytics
    package = Path(ultralytics.__file__).parent
    names = ['engine/model.py','engine/trainer.py','models/yolo/detect/train.py',
             'models/yolo/detect/val.py','nn/tasks.py','nn/modules/head.py','utils/loss.py',
             'utils/tal.py','utils/torch_utils.py','data/dataset.py','data/base.py',
             'data/augment.py','data/utils.py','cfg/default.yaml']
    return [package/p for p in names]


@contextmanager
def gpu_lock():
    # E05 already supplies the lock shared by E06/E07; acquire it in the same order.
    with (E05/'.training.lock').open('a') as shared, (HERE/'.training.lock').open('a') as local:
        try:
            for stream in (shared, local):
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('E05/E06/E07/E08 已有 GPU 作业，请勿并发启动') from None
        yield


def gpu_ready(torch):
    pids = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'], text=True)
    others = [p.strip() for p in pids.splitlines() if p.strip().isdigit() and int(p.strip()) != os.getpid()]
    if others or not torch.cuda.is_available():
        raise ValueError(f'GPU 非空闲或 CUDA 不可用：其他计算进程 {others}')


def prepare():
    import yaml
    if sha(INITIAL) != INITIAL_SHA:
        raise ValueError('E07 归档权重与已完成实验 best.pt hash 不符')
    run = HERE/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_s42_FieldFT_'+uuid4().hex[:6])
    run.mkdir(parents=True, exist_ok=False)
    record = dict(experiment_id='E08', variant='FieldFT', run_id=run.name, created_utc=now(),
        status='preparing', training_started=False, training={}, test_images_or_labels_opened=False)
    dump(run/'run_record.json', record)
    try:
        torch = runtime(run)
        from ultralytics import YOLO
        shutil.copy2(INITIAL, run/'init.pt')
        model = YOLO(str(run/'init.pt')).model.cpu().float().eval()
        base.check_nano(model, 1)
        if model.names != {0:'football'} or hasattr(model, 'teacher_model') or hasattr(model, 'projector'):
            raise ValueError('E07 初始化必须是单类普通 nano 学生')
        model.end2end = False
        with torch.inference_mode():
            raw = model(torch.zeros(2,3,640,640))[0]
        if list(raw.shape) != [2,5,8400] or not torch.isfinite(raw).all():
            raise ValueError('one-to-many 输出契约失败')
        counts = dataset_view(run)
        (run/'train.yaml').write_text(yaml.safe_dump(training_config(run), sort_keys=False))
        shared = base.module('e08_train', ROOT/'script/model-training/train.py')
        shared.build_plan(shared.parse_args(['--config',str(run/'train.yaml')]))
        sources = [HERE/'e08.py', HERE/'start_training.sh', HERE/'status.sh', HERE/'train.template.yaml',
            E05/'e05.py', ROOT/'script/model-training/train.py', ROOT/'script/common/dataset_config.py']
        for path in sources:
            target = run/'source'/path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        libs = library_files()
        dump(run/'library_contract.json', dict(torch=torch.__version__, ultralytics=base.VERSION,
            sources={str(p):sha(p) for p in libs}))
        protected = sources + libs + [INITIAL, DATA_YAML, run/'init.pt',run/'train.yaml',
            run/'dataset.train-val.yaml',run/'dataset_inventory.json',run/'data_audit.json',
            run/'train_val_expected_hashes.json',run/'library_contract.json',E05/'assets/yolo26n.pt']
        dump(run/'protected_inputs.json', {str(p):sha(p) for p in protected})
        (run/'source/git_status.txt').write_text(subprocess.check_output(['git','status','--short'], cwd=ROOT, text=True))
        record.update(status='prepared', data=counts, dataset_version='v2', method='supervised fine-tuning; no distillation',
            initialization=dict(path=str(INITIAL),sha256=INITIAL_SHA,source_experiment='E07',source_best_epoch=19,
                new_optimizer=True, resume_E07=False, classification_head_reinitialized=False),
            source_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip())
        dump(run/'prepare_environment.json', dict(python=sys.version, executable=sys.executable,
            torch=torch.__version__, ultralytics=base.VERSION, raw_shape=list(raw.shape), optimizer_steps=0))
        dump(run/'run_record.json',record)
        dump(run/'input_integrity.prepared.json',verify(run))
        dump(HERE/'LOCAL_READY.json',dict(run=str(run),utc=now()))
        print(f'PREPARED: {run}\n尚未正式训练；下一步 smoke。',flush=True)
    except BaseException as exc:
        record.update(status='prepare_failed',error=repr(exc))
        dump(run/'run_record.json',record)
        raise


def audit_trainer(trainer, run, initial=False, smoke=False):
    torch = sys.modules['torch']
    base.check_nano(trainer.model,1)
    record = load(run/'run_record.json')
    expected = run/'smoke/train' if smoke else run/'train'
    if (trainer.save_dir.resolve() != expected.resolve() or trainer.model.names != {0:'football'}
            or trainer.args.distill_model is not None or trainer.args.dis != 0
            or hasattr(trainer.model,'teacher_model') or hasattr(trainer.model,'projector')
            or trainer.data.get('test') or not trainer.args.nms or type(trainer.optimizer).__name__ != 'AdamW'
            or any(len(loader.dataset) != record['data'][s]['images'] for loader,s in
                   ((trainer.train_loader,'train'),(trainer.test_loader,'val')))):
        raise ValueError('实际模型、优化器、数据、分支或输出目录与 E08 设计不一致')
    if initial:
        from ultralytics import YOLO
        state = YOLO(str(run/'init.pt')).model.float().state_dict()
        if any(not torch.equal(v.cpu(), state[k]) for k,v in trainer.model.state_dict().items()):
            raise ValueError('首次更新前权重与 E07 不一致，可能重置了分类头')
    return dict(parameters=sum(p.numel() for p in trainer.model.parameters()),
        no_teacher_or_projector=True, distillation_disabled=True, initialization_exact=initial,
        training_dual_heads=True, validation_one_to_many=True, optimizer=type(trainer.optimizer).__name__,
        amp=trainer.amp, accumulate=trainer.accumulate,
        groups=[{k:v for k,v in g.items() if k!='params'} for g in trainer.optimizer.param_groups])


def smoke(run):
    """One real batch update and native checkpoint recovery, in a disposable view."""
    import yaml
    with gpu_lock():
        torch = runtime(run)
        verify(run)
        gpu_ready(torch)
        if (run/'smoke').exists():
            raise FileExistsError('保留既有 smoke；需要重试时另建 run')
        from ultralytics.models.yolo.detect import DetectionTrainer
        from ultralytics.utils.torch_utils import autocast
        config = yaml.safe_load((run/'train.yaml').read_text())
        config.update(project=str(run/'smoke'),workers=0,plots=False,save_period=-1)
        torch.cuda.reset_peak_memory_stats()
        trainer = DetectionTrainer(overrides=config)
        trainer._setup_train()
        audit = audit_trainer(trainer,run,initial=True,smoke=True)
        trainer._model_train()
        batch = trainer.preprocess_batch(next(iter(trainer.train_loader)))
        batch_shape, batch_boxes = list(batch['img'].shape), int(len(batch['cls']))
        if batch_shape != [config['batch'],3,config['imgsz'],config['imgsz']]:
            raise ValueError('实际 batch 形状与配置不同')
        before = {k:p.detach().clone() for k,p in trainer.model.named_parameters() if p.requires_grad}
        attempts = []
        for _ in range(8):
            trainer.optimizer.zero_grad(set_to_none=True)
            with autocast(trainer.amp):
                losses, items = trainer.model(batch)
                loss = losses.sum()
            if not torch.isfinite(loss) or not all(bool(torch.isfinite(v).all()) for v in items.values()):
                raise ValueError('smoke loss 非有限')
            trainer.scaler.scale(loss).backward()
            grads = [p.grad for p in trainer.model.parameters() if p.grad is not None]
            finite = bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
            nonzero = finite and any(bool(g.abs().sum()>0) for g in grads)
            old_scale = trainer.scaler.get_scale()
            trainer.optimizer_step()
            applied = trainer.scaler.get_scale() >= old_scale
            attempts.append(dict(scale_before=old_scale,scale_after=trainer.scaler.get_scale(),
                optimizer_update_applied=applied,gradient_tensors=len(grads),finite=finite,nonzero=nonzero))
            if applied:
                if not finite or not nonzero:
                    raise ValueError('更新时梯度无效')
                break
        else:
            raise ValueError('8 次 AMP 标定后仍未实际更新')
        changed = sum(not torch.equal(p.detach(),before[k]) for k,p in trainer.model.named_parameters() if k in before)
        if not changed or not all(bool(torch.isfinite(p).all()) for p in trainer.model.parameters()):
            raise ValueError('学生未实际更新或参数出现非有限值')
        trainer.epoch = 0
        trainer.fitness = trainer.best_fitness = 0.0
        trainer.save_model()
        checkpoint = trainer.last
        loss_snapshot = {k:float(v.sum()) for k,v in items.items()}
        del before, batch, loss, losses, items, grads, trainer
        torch.cuda.empty_cache()
        restored = DetectionTrainer(overrides=dict(model=str(checkpoint),resume=str(checkpoint),device='0'))
        restored._setup_train()
        audit_trainer(restored,run,smoke=True)
        if restored.start_epoch != 1 or not restored.optimizer.state:
            raise ValueError('原生恢复未还原 epoch/optimizer')
        result = dict(status='passed',utc=now(),formal_training_started=False,optimizer_steps=1,
            batch_size=config['batch'],image_size=config['imgsz'],model=audit,amp_attempts=attempts,
            actual_batch_shape=batch_shape,augmented_gt_boxes=batch_boxes,loss_items=loss_snapshot,
            changed_parameter_tensors=changed,native_resume_epoch=restored.start_epoch,
            native_resume_optimizer_loaded=True,
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            train_yaml_sha256=sha(run/'train.yaml'),input_integrity=verify(run))
        dump(run/'preflight.json',result)
        print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


def train(run, resume=False, dry_run=False):
    with gpu_lock():
        torch = runtime(run)
        integrity = verify(run)
        preflight = load(run/'preflight.json')
        if preflight.get('status') != 'passed' or preflight['train_yaml_sha256'] != sha(run/'train.yaml'):
            raise ValueError('请先通过同一配置的 smoke')
        record = load(run/'run_record.json')
        if record['status'] not in ('prepared','training','training_failed'):
            raise ValueError(f"当前状态不能训练：{record['status']}")
        if not resume and (run/'train').exists():
            raise FileExistsError('train 已存在；用 --resume 恢复，不覆盖或生成 train2')
        shared = base.module('e08_train',ROOT/'script/model-training/train.py')
        if resume:
            checkpoint = run/'train/weights/resume-last.pt'
            ckpt = torch.load(checkpoint,map_location='cpu',weights_only=False)
            prior = ckpt.get('train_args',{})
            if (ckpt.get('epoch',-1)<0 or not ckpt.get('optimizer') or prior.get('distill_model')
                    or prior.get('data') != str(run/'dataset.train-val.yaml')
                    or prior.get('project') != str(run) or prior.get('name') != 'train'):
                raise ValueError('不是 E08 的完整普通训练恢复副本')
            source,args = shared.build_plan(shared.parse_args(['--resume',str(checkpoint),'--device','0']))
        else:
            source,args = shared.build_plan(shared.parse_args(['--config',str(run/'train.yaml')]))
        if dry_run:
            print(json.dumps(dict(model=source,args=args,smoke='passed',formal_training_started=False),ensure_ascii=False,indent=2))
            return
        gpu_ready(torch)
        from ultralytics import YOLO
        model = YOLO(source,task='detect')
        def ready(t):
            dump(run/'formal_setup.json',audit_trainer(t,run,initial=not resume))
            dump(run/'train.effective.json',vars(t.args))
        def saved(t):
            if t.last.exists():
                temp = t.wdir/'resume-last.pt.tmp'
                shutil.copy2(t.last,temp)
                temp.replace(t.wdir/'resume-last.pt')
        def progress(t):
            with t.csv.open() as stream:
                rows = list(csv.DictReader(stream))
            dump(run/'progress.json',dict(utc=now(),epochs_completed=len(rows),requested_epochs=t.epochs,
                final_validation=t.epoch+1>len(rows),metrics=t.metrics,best_fitness=t.best_fitness))
        for event,cb in [('on_pretrain_routine_end',ready),('on_model_save',saved),('on_fit_epoch_end',progress)]:
            model.add_callback(event,cb)
        if resume:
            record['training'].setdefault('resume_events',[]).append(dict(utc=now(),sha256=sha(source)))
        record.update(status='training',training_started=True,pid=os.getpid())
        record.pop('error',None)
        dump(run/'run_record.json',record)
        dump(run/'input_integrity.before_training.json',integrity)
        dump(run/'training_environment.json',dict(python=sys.version,executable=sys.executable,
            torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
            nvidia_smi=subprocess.check_output(['nvidia-smi'],text=True)))
        started = time.perf_counter()
        try:
            model.train(**args)
            dump(run/'input_integrity.after_training.json',verify(run))
            for name in ('best','last'):
                base.check_nano(YOLO(str(run/f'train/weights/{name}.pt')).model,1)
            record.update(status='trained',completed_utc=now())
            record['training'].update(elapsed_seconds=time.perf_counter()-started,
                checkpoints={n:dict(path=str(run/f'train/weights/{n}.pt'),sha256=sha(run/f'train/weights/{n}.pt')) for n in ('best','last')})
        except BaseException as exc:
            record.update(status='training_failed',error=repr(exc))
            raise
        finally:
            dump(run/'run_record.json',record)
        print('E08 正式训练完成；best.pt 已记录，后续请做同口径 Val 对照。',flush=True)


def validate(run, device):
    """Post-training E07/E08 comparison on v2 Val using the native validator."""
    with gpu_lock():
        torch = runtime(run)
        verify(run)
        record = load(run/'run_record.json')
        if record['status'] != 'trained':
            raise ValueError('请先完成 E08 正式训练')
        best = run/'train/weights/best.pt'
        if sha(best) != record['training']['checkpoints']['best']['sha256']:
            raise ValueError('E08 best.pt hash 变化')
        if device != 'cpu':
            gpu_ready(torch)
        from ultralytics import YOLO
        output = run/('val_compare_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:6])
        output.mkdir()
        options = dict(data=str(run/'dataset.train-val.yaml'),split='val',imgsz=640,batch=4,
            device=device,workers=4,half=False,nms=True,conf=0.001,iou=0.7,max_det=300,plots=True)
        results = {}
        for name,checkpoint in (('E07',run/'init.pt'),('E08',best)):
            model = YOLO(str(checkpoint))
            model.model.end2end = False
            metrics = model.val(**options,project=str(output),name=name,exist_ok=False)
            results[name] = dict(checkpoint=str(checkpoint),sha256=sha(checkpoint),metrics=metrics.results_dict)
        dump(output/'comparison.json',dict(models=results,arguments=options,utc=now(),
            input_integrity=verify(run),test_images_or_labels_opened=False,
            precision_recall_policy='native validator max-F1 operating point, not fixed conf=0.45',
            no_ball_false_positive_rate=None,scene_metrics=None))
        print(output/'comparison.json')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','verify','smoke','train','validate','status'))
    p.add_argument('--run')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--device',choices=('0','cpu'),default='0',help='仅影响训练后的 validate')
    args = p.parse_args()
    if args.stage == 'prepare':
        prepare()
        return
    run = run_path(args.run)
    if args.stage == 'verify':
        print(json.dumps(verify(run),ensure_ascii=False,indent=2))
    elif args.stage == 'smoke':
        smoke(run)
    elif args.stage == 'train':
        train(run,args.resume,args.dry_run)
    elif args.stage == 'validate':
        validate(run,args.device)
    else:
        record = load(run/'run_record.json')
        print(f"运行：{run}\n状态：{record['status']}；正式训练已启动：{record['training_started']}")
        if (run/'preflight.json').exists():
            print('单批检查：'+load(run/'preflight.json')['status'])
        if (run/'progress.json').exists():
            print(json.dumps(load(run/'progress.json'),ensure_ascii=False,indent=2))
        if record.get('error'):
            print('错误：'+record['error'])


if __name__ == '__main__':
    main()
