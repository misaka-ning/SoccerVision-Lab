import json,sys,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'runs/full_eval_512x384'
sys.path.insert(0,str(ROOT/'yolo'))
import report_k230_vs_yolo as agg
agg.W,agg.H=512,384
import compare_original_optimized as common
items=json.loads((OUT/'manifest.json').read_text()); assert len({Path(x['image']).stem for x in items})==len(items)
backends={}
for label,base in [('pc',OUT/'pc'),('k230',OUT)]:
 results={}; masks={}
 for i,item in enumerate(items):
  stem=Path(item['image']).stem; folder=base/('batch_%04d'%(i//16)); p=folder/(stem+'.json'); m=folder/(stem+'.mask')
  assert p.is_file() and m.is_file(),f'Missing {label} {stem}'
  row=json.loads(p.read_text()); assert row['input_sha256']==item['sha256']; assert m.stat().st_size==24576
  results[stem]=row; masks[stem]=m
 backends[label]=(results,masks)
report={'resolution':[512,384],'images':len(items),'preprocessing':'PIL RGB bilinear direct resize; identical uint8 NCHW bytes; PC float32 /255; K230 embedded normalization','confidence':.25,'nms_iou':.45,'ap_note':'COCO AP computed from predictions retained at confidence >=0.25; not low-threshold benchmark AP','models':{}}
for name in ['yolo11_multitask_512x384.onnx','yolo11_multitask_512x384_uint8_nchw.kmodel']:
 report['models'][name]=hashlib.sha256((ROOT/'runs/optimized'/name).read_bytes()).hexdigest()
for label,(results,masks) in backends.items():
 report[label]={}
 for sub in ['lack-of-robot','robot-only/test']:
  base=ROOT/'data/torso21_combined/test'/sub
  report[label][sub]=agg.dataset_eval(base,results,masks,sub=='lack-of-robot')
per=[]
annotations={}
for sub in ['lack-of-robot','robot-only/test']:
 base=ROOT/'data/torso21_combined/test'/sub
 data=json.loads((base/'_annotations.coco.json').read_text())
 cats={x['id']:x['name'].lower() for x in data['categories']}
 by_id={}
 for ann in data['annotations']:
  name=cats[ann['category_id']]
  if name not in common.LABELS: continue
  x,y,w,h=ann['bbox']; by_id.setdefault(ann['image_id'],[]).append((common.LABELS.index(name),np.array([x,y,x+w,y+h])))
 for im in data['images']:
  annotations[sub+'/'+im['file_name']]=(im,by_id.get(im['id'],[]),base)
def segmentation_counts(pred,gt):
 i=int((pred&gt).sum());u=int((pred|gt).sum());p=int(pred.sum());g=int(gt.sum())
 return {'iou':i/u if u else 1.,'dice':2*i/(p+g) if p+g else 1.,'pixel_accuracy':float((pred==gt).mean()),'precision':i/p if p else 1.,'recall':i/g if g else 1.}

for item in items:
 stem=Path(item['image']).stem
 a=np.unpackbits(np.fromfile(backends['pc'][1][stem],dtype='uint8'),bitorder='little').astype(bool)
 b=np.unpackbits(np.fromfile(backends['k230'][1][stem],dtype='uint8'),bitorder='little').astype(bool)
 inter=int((a&b).sum()); union=int((a|b).sum())
 per.append({'image':item['key'],'pc':backends['pc'][0][stem],'k230':backends['k230'][0][stem],'pc_k230_mask_iou':inter/union if union else 1.,'mask_pixel_agreement':float(np.mean(a==b))})
 im,gt,base=annotations[item['key']]
 truth=None
 if im.get('line_mask'):
  truth=np.asarray(Image.open(base/im['line_mask']).convert('L').resize((512,384),Image.Resampling.NEAREST)).ravel()>127
 for label,mask in [('pc',a),('k230',b)]:
  ds=[]
  for d in per[-1][label]['detections']:
   box=np.array(d['box_xyxy'])*[im['width']/512,im['height']/384,im['width']/512,im['height']/384]
   ds.append((common.LABELS.index(d['label']),d['score'],box))
  per[-1][label+'_detection_metrics']=common.det_metrics(ds,gt)
  per[-1][label+'_segmentation_metrics']=segmentation_counts(mask,truth) if truth is not None else None
(OUT/'per_image_comparison.json').write_text(json.dumps(per,indent=2)); (OUT/'comparison.json').write_text(json.dumps(report,indent=2))
md=['# 512×384 全测试集：K230 量化模型与 PC FP32 对比','','覆盖全部 '+str(len(items))+' 张，616 张足球/门柱/白线 + 296 张机器人。使用相同预处理输入字节，逐张校验 SHA256。','','检测置信度 0.25，类别内 NMS IoU 0.45；以下 AP 使用此阈值筛选后的预测，非低阈值标准基准。白线 logits > 0，真值 nearest 缩放到 512×384。机器人数据无白线真值，不计算其分割精度。','','| 数据集 | 指标 | PC FP32 | K230 量化 | 差值 |','|---|---|---:|---:|---:|']
for sub in report['pc']:
 for key in ['coco_map_50_95','coco_ap50','coco_ap75','coco_ar100']:
  a=report['pc'][sub][key];b=report['k230'][sub][key];md.append(f'| {sub} | {key} | {a:.6f} | {b:.6f} | {b-a:+.6f} |')
 for key in ['iou','dice','pixel_accuracy']:
  if report['pc'][sub]['line_segmentation']:
   a=report['pc'][sub]['line_segmentation'][key];b=report['k230'][sub]['line_segmentation'][key];md.append(f'| {sub} | 白线 {key} | {a:.6f} | {b:.6f} | {b-a:+.6f} |')
md+=['','各类别 AP、TP/FP/FN 见 comparison.json；逐图框、置信度、检测匹配、白线真值指标和 PC/K230 mask 一致性见 per_image_comparison.json。COCO 指标为 -1 表示该类别无可评估真值。二值 mask 位序为 little-endian，尺寸 384×512。']
(OUT/'comparison.md').write_text('\n'.join(md)+'\n'); (ROOT/'K230/512x384_全测试集对比报告.md').write_text('\n'.join(md)+'\n'); print('\n'.join(md))
