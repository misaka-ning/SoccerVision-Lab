import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
r=json.loads((OUT/'results.json').read_text());old=json.loads((ROOT/'result/reference_v3_native_eval_20260910/comparison_metrics.json').read_text());prev=json.loads((ROOT/'runs/full_eval_512x384/comparison.json').read_text())
res=r['results'];assert set(res)=={'384x384','512x384'}
for size in res: assert sum(x['images'] for x in res[size].values())==912
md=['# YOLO PC 输入尺寸受控实验：384×384 与 512×384','','## 结论','',
'**对于当前这份 YOLO11 权重，384×384 的 PC 检测确实优于 512×384。此前的下降既有输入尺寸／比例变化的影响，也有检测阈值变化的影响，不能只归因于其中一个。**',
'- 固定置信度 0.001：场景 mAP50:95 为 **0.3984 → 0.3793**（−1.91 个百分点），机器人为 **0.5273 → 0.4781**（−4.92 个百分点）。',
'- 固定置信度 0.25：场景为 **0.3877 → 0.3622**（−2.55 个百分点），机器人为 **0.5129 → 0.4643**（−4.86 个百分点）。',
'- 同源图网格白线 IoU 为 **0.7082 → 0.7061**（−0.21 个百分点），Dice 为 **0.8292 → 0.8277**（−0.14 个百分点），属于小幅下降。',
'- 因此，增大输入对这份未重训的权重并非普遍有益；本实验同时把 1:1 改为 4:3，只能证明尺寸／比例变化的总体影响，尚不能确定内部机制。',
'- 下一候选应为 **384×384 KModel**，再测同输入量化精度和板端 FPS 后选择部署尺寸；当前结果尚不能保证其 K230 精度和速度一定更优。本次未编译或替换板端模型。','',
'## 实验范围与控制条件','',
'使用同一个 `runs/yolo_total100/yolo11_multitask.pt` checkpoint，在完整 912 张测试集上分别执行 384×384 和 512×384 PC FP32 推理。模型未重新训练，未重新量化；不使用 GPU 或串口。',
'- 两个尺寸均采用 PIL RGB bilinear direct resize 和 `/255`；高度均为 384，宽度从 384 改为 512。因此实验比较的是“输入尺寸及长宽比变化”的总体影响，不能单独分离像素数与比例效应。',
'- 检测采用相同的单一最佳类别解码、类别内 NMS IoU 0.45、最多 100 个最终预测和 COCO maxDets=100；分别统计置信度 0.001、0.25 两档。',
'- 白线先对模型 logits 做 sigmoid，再以 torch bilinear、align_corners=False 映射到原图分辨率，最后用概率 >0.5 二值化；与原图白线真值统计 micro 指标。两个尺寸共享完全相同的真值网格。',
'- 全部 616 张 lack-of-robot 计算白线指标；296 张 robot-only/test 无白线真值，分割指标保持 null。',
'- 512×384 新旧 ONNX 仅 producer_version 标记不同（2.5.1 与 2.13.0）；去除此字段后完整模型 protobuf 完全一致，计算图与权重一致。','',
'## 1. 检测：两个尺寸 × 两个阈值','',
'| 分片 | 指标 | 384×384 / 0.001 | 384×384 / 0.25 | 512×384 / 0.001 | 512×384 / 0.25 |','|---|---|---:|---:|---:|---:|']
for sub in ['lack-of-robot','robot-only/test']:
 for key in ['map_50_95','ap50','ap75','ar100']:
  vals=[res[size][sub]['detection'][str(t)][key] for size,t in [('384x384',.001),('384x384',.25),('512x384',.001),('512x384',.25)]]
  md.append('| '+sub+' / '+key+' | '+' | '.join(f'{v:.6f}' for v in vals)+' |' if False else '| '+sub+' | '+key+' | '+' | '.join(f'{v:.6f}' for v in vals)+' |')
md+=['','## 2. 分离尺寸与阈值的影响','','以下差值为 mAP50:95 的百分点变化，负值表示下降。','','| 分片 | 仅尺寸变化，阈值 0.001 | 仅尺寸变化，阈值 0.25 | 仅阈值变化，尺寸 384×384 | 仅阈值变化，尺寸 512×384 |','|---|---:|---:|---:|---:|']
decomposition={}
for sub in ['lack-of-robot','robot-only/test']:
 a=res['384x384'][sub]['detection']['0.001']['map_50_95'];b=res['384x384'][sub]['detection']['0.25']['map_50_95'];c=res['512x384'][sub]['detection']['0.001']['map_50_95'];d=res['512x384'][sub]['detection']['0.25']['map_50_95']
 vals=[100*(c-a),100*(d-b),100*(b-a),100*(d-c)];decomposition[sub]={'size_at_0001_pp':vals[0],'size_at_025_pp':vals[1],'threshold_at_384_pp':vals[2],'threshold_at_512_pp':vals[3]}
 md.append('| '+sub+' | '+' | '.join(f'{v:+.3f}' for v in vals)+' |')
md+=['','尺寸差值来自相同评估代码，故可归因于本实验中的输入尺寸／长宽比变化；不能进一步断言是训练比例、特征尺度或具体层导致。阈值差值来自对同一批推理结果的过滤，直接体现低分预测被丢弃对 AP 的影响。','',
'## 3. 按类别定位差异（置信度 0.001）','','| 分片／类别 | 384×384 AP50:95 | 512×384 AP50:95 | Δ（百分点） |','|---|---:|---:|---:|']
for sub,label in [('lack-of-robot','ball'),('lack-of-robot','goalpost'),('robot-only/test','robot')]:
 a=res['384x384'][sub]['detection']['0.001']['per_class_ap'][label];b=res['512x384'][sub]['detection']['0.001']['per_class_ap'][label]
 md.append(f'| {sub} / {label} | {a:.6f} | {b:.6f} | {100*(b-a):+.3f} |')
md+=['','lack-of-robot 标注实际含 1 个 robot 实例；该类别保留在 COCO 分片平均中。机器人主体结论使用独立 robot-only 分片。','',
'## 4. 白线：统一原图网格','','| 指标 | 384×384 PC | 512×384 PC | Δ（百分点） |','|---|---:|---:|---:|']
for key in ['iou','dice','precision','recall','pixel_accuracy']:
 a=res['384x384']['lack-of-robot']['segmentation'][key];b=res['512x384']['lack-of-robot']['segmentation'][key];md.append(f'| {key} | {a:.6f} | {b:.6f} | {(b-a)*100:+.3f} |')
md+=['','这里与此前本轮 PC/K230 报告的白线指标不能直接做差：此前在 512×384 模型网格上统计，本实验统一在源图网格上统计，并在概率上做插值后再阈值化。','',
'## 5. 与既有报告的复核','','| 分片 | 历史 PC 384×384 / 0.001 mAP | 本实验相同名义设置 mAP | 上轮 PC 512×384 / 0.25 mAP | 本实验相同名义设置 mAP |','|---|---:|---:|---:|---:|']
for sub,oldsub in [('lack-of-robot','lack_of_robot'),('robot-only/test','robot_only')]:
 md.append(f"| {sub} | {old[oldsub]['yolo11']['coco_map_50_95']:.6f} | {res['384x384'][sub]['detection']['0.001']['map_50_95']:.6f} | {prev['pc'][sub]['coco_map_50_95']:.6f} | {res['512x384'][sub]['detection']['0.25']['map_50_95']:.6f} |")
md+=['','上轮 PC/K230 最多保存 50 个最终检测，本实验为两个尺寸统一使用 100 个。历史 PC 只留下聚合指标，预处理插值实现、NMS 细节等未完整保存在该结果目录，不能把历史数值无法复现的部分自动归因于尺寸。训练尺寸记录仍存在冲突：当前训练代码为 5:3，旧报告声称训练匹配 384×384，checkpoint 未保存训练参数，不能确认实际训练尺寸。','',
'## 6. 文件与复现','','- `runs/pc_resolution_control/results.json`：两尺寸、两阈值的 COCO 指标与源图白线统计。','- `runs/pc_resolution_control/384x384/`、`512x384/`：每尺寸 912 张逐图检测及分割统计，有真值图像附模型网格 mask PNG。','- `runs/pc_resolution_control/export_equivalence.json`：新旧 512×384 导出一致性核验。','- `runs/pc_resolution_control/evaluation.log`：全量推理与 COCOeval 日志。','- 执行 `.conda/yolo11-mtl/bin/python runs/pc_resolution_control/evaluate.py`，再运行同目录 `report.py` 可复现报告；已有逐图缓存可复用，改模型或协议需另设目录。','',
'Checkpoint SHA256：`'+r['weights_sha256']+'`。']
md+=['','## 7. 此前 PC 到 K230 差距的分步拆解','',
'以下选择统一路径：先在 0.001 阈值下改尺寸，再在 512×384 下提高阈值，最后切换到同输入 K230 量化模型。各步骤为 mAP50:95 的百分点差；分解路径固定，换一种步骤顺序时尺寸与阈值项会因交互而不同。','',
'| 分片 | 尺寸／比例变化 | 阈值 0.001→0.25 | PC→K230 量化部署 | 合计 |','|---|---:|---:|---:|---:|']
for sub in ['lack-of-robot','robot-only/test']:
 a=res['384x384'][sub]['detection']['0.001']['map_50_95'];c=res['512x384'][sub]['detection']['0.001']['map_50_95'];d=res['512x384'][sub]['detection']['0.25']['map_50_95'];k=prev['k230'][sub]['coco_map_50_95']
 assert abs(d-prev['pc'][sub]['coco_map_50_95'])<1e-12
 md.append('| '+sub+' | '+' | '.join(f'{100*v:+.3f}' for v in [c-a,d-c,k-d,k-a])+' |')
md+=['','本实验的 512×384／0.25 检测 mAP 与上轮 PC 结果精确复现；本数据上将最终检测上限从 50 统一为 100 未改变该阈值下的 mAP。历史 384×384／0.001 的 mAP 近似复现：场景差约 0.12 个百分点，机器人差约 0.003 个百分点，远小于本次受控测得的尺寸差距。']
(OUT/'decomposition.json').write_text(json.dumps(decomposition,indent=2));text='\n'.join(md)+'\n';(OUT/'report.md').write_text(text);(ROOT/'K230/YOLO_PC_384x384与512x384_受控对比报告.md').write_text(text)
print(json.dumps(decomposition,indent=2))
