import sys,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import onnxruntime as ort
ROOT=Path('/home/sunteng/codes/rfdetr_yolo'); OUT=ROOT/'runs/k230_512x384_eval'
sys.path.insert(0,str(ROOT/'yolo'))
import compare_original_optimized as common
import nncase
samples=[ROOT/'data/torso21_combined/test/lack-of-robot/hust__valid__2077.jpg',ROOT/'data/torso21_combined/test/robot-only/test/HD1080_SN11848121_10-07-55_left_frame_003810.jpg']
report={'status':'PC and simulator only; K230 hardware pending','preprocessing':'PIL RGB bilinear direct resize; uint8 NCHW; FP32 /255','confidence':.25,'nms_iou':.45,'segmentation_logit_threshold':0,'samples':[],'models':{}}
def metrics(p,g):
 i=int((p&g).sum()); u=int((p|g).sum()); s=int(p.sum()+g.sum())
 return {'iou':i/u if u else 1.,'dice':2*i/s if s else 1.,'pixel_accuracy':float((p==g).mean())}
def panel(image,dets,mask,title):
 im=image.resize((640,480)); m=Image.fromarray(mask.astype('uint8')*95).resize(im.size,Image.Resampling.NEAREST)
 ov=Image.new('RGBA',im.size,(0,220,255,0));ov.putalpha(m);im=Image.alpha_composite(im.convert('RGBA'),ov).convert('RGB');d=ImageDraw.Draw(im)
 for c,s,b in dets:
  b=np.asarray(b)*[640/image.width,480/image.height,640/image.width,480/image.height]
  d.rectangle(tuple(b),outline=('red','lime','blue')[c],width=2);d.text((b[0],max(25,b[1]-12)),f'{common.LABELS[c]} {s:.3f}',fill='yellow')
 d.rectangle((0,0,640,23),fill='white');d.text((6,5),title,fill='black');return im
for W,H in [(384,288),(512,384)]:
 common.W,common.H=W,H
 name=f'{W}x{H}'; onnx=ROOT/f'runs/optimized/yolo11_multitask_{name}.onnx'; km=ROOT/f'runs/optimized/yolo11_multitask_{name}_uint8_nchw.kmodel'
 sess=ort.InferenceSession(str(onnx),providers=['CPUExecutionProvider']); sim=nncase.Simulator();sim.load_model(km.read_bytes())
 report['models'][name]={'kmodel_bytes':km.stat().st_size,'sha256':hashlib.sha256(km.read_bytes()).hexdigest(),'input_shape':list(sim.get_input_shape(0)),'output_shapes':[list(sim.get_output_shape(i)) for i in range(sim.outputs_size)]}
 for path in samples:
  dest=OUT/name/path.stem;dest.mkdir(parents=True,exist_ok=True); im=Image.open(path).convert('RGB'); u=np.ascontiguousarray(np.asarray(im.resize((W,H),Image.Resampling.BILINEAR)).transpose(2,0,1)[None]);u.tofile(dest/'input_uint8_nchw.bin')
  pc=sess.run(None,{sess.get_inputs()[0].name:u.astype('float32')/255});sim.set_input_tensor(0,nncase.RuntimeTensor.from_numpy(u));sim.run(); quant=[sim.get_output_tensor(i).to_numpy().copy() for i in range(sim.outputs_size)]
  data=json.loads((path.parent/'_annotations.coco.json').read_text());cats={x['id']:x['name'].lower() for x in data['categories']}; iid=next(x['id'] for x in data['images'] if x['file_name']==path.name);gt=[]
  for a in data['annotations']:
   if a['image_id']==iid and cats[a['category_id']] in common.LABELS:
    x,y,w,h=a['bbox'];gt.append((common.LABELS.index(cats[a['category_id']]),np.array([x,y,x+w,y+h])))
  mp=path.parent/'line_masks'/f'{path.stem}.png';g=np.asarray(Image.open(mp).convert('L').resize((W,H),Image.Resampling.NEAREST))>127 if mp.exists() else None
  row={'image':str(path),'size':name,'ground_truth':[{'label':common.LABELS[c],'box_xyxy':b.tolist()} for c,b in gt],'segmentation_ground_truth':str(mp) if g is not None else None};panels=[]
  for label,arr in [('pc',pc),('simulator',quant)]:
   det,seg=arr;assert det.shape==(1,7,(W//8)*(H//8)+(W//16)*(H//16)+(W//32)*(H//32));assert seg.shape==(1,1,H,W)
   det.astype('float32').tofile(dest/f'{label}_detections.bin');seg.astype('float32').tofile(dest/f'{label}_seg_logits.bin');mask=seg[0,0]>0;ds=common.decode(det[0],im.size)
   row[label]={'detections':[{'label':common.LABELS[c],'score':s,'box_xyxy':b.tolist()} for c,s,b in ds],'detection_metrics':common.det_metrics(ds,gt),'segmentation_metrics':metrics(mask,g) if g is not None else None}
   Image.fromarray(mask.astype('uint8')*255).save(dest/f'{label}_mask.png');p=panel(im,ds,mask,f'{label.upper()} {name}');p.save(dest/f'{label}_overlay.jpg');panels.append(p)
  row['pc_vs_simulator']={}
  for label,a,b in zip(['detections','segmentation'],pc,quant):
   a=a.astype('float64').ravel();b=b.astype('float64').ravel();row['pc_vs_simulator'][label]={'mae':float(np.abs(a-b).mean()),'cosine':float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))}
  panels.append(panel(im,[(c,1,b) for c,b in gt],g if g is not None else np.zeros((H,W),bool),'GT' if g is not None else 'GT boxes; white-line GT unavailable'))
  combined=Image.new('RGB',(1920,480));[combined.paste(p,(i*640,0)) for i,p in enumerate(panels)];combined.save(dest/'pc_simulator_gt.jpg');(dest/'results.json').write_text(json.dumps(row,indent=2));report['samples'].append(row)
(OUT/'pc_simulator_results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
