"""CPU-only factorial comparison: input size x detection confidence."""
import contextlib,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import onnx
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
torch.set_num_threads(4)
LABELS=['ball','robot','goalpost']; THRESHOLDS=[.001,.25]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=onnx.load(ROOT/'runs/optimized/yolo11_multitask_512x384.onnx'); new=onnx.load(OUT/'yolo_512x384_verified.onnx')
old.producer_version=new.producer_version=''
assert old.SerializeToString()==new.SerializeToString(), 'ONNX differs beyond producer version'
del old,new
cohorts={};manifest=[]
for sub in ['lack-of-robot','robot-only/test']:
 base=ROOT/'data/torso21_combined/test'/sub; coco=COCO(str(base/'_annotations.coco.json'));cohorts[sub]=(base,coco)
 for im in sorted(coco.dataset['images'],key=lambda r:r['file_name']):manifest.append((sub,im))
assert len(manifest)==912

def decode(pred,size,w,h):
 scores=pred[4:].max(axis=0); classes=pred[4:].argmax(axis=0)
 idx=np.flatnonzero(scores>=.001);s=scores[idx];c=classes[idx];xy=pred[:4,idx].T.astype('float64');boxes=np.empty_like(xy)
 boxes[:,:2]=xy[:,:2]-xy[:,2:]/2;boxes[:,2:]=xy[:,:2]+xy[:,2:]/2
 boxes*=np.array([size[0]/w,size[1]/h]*2);boxes[:,[0,2]]=np.clip(boxes[:,[0,2]],0,size[0]);boxes[:,[1,3]]=np.clip(boxes[:,[1,3]],0,size[1]);kept=[]
 for cl in range(3):
  order=np.flatnonzero(c==cl);order=order[np.argsort(-s[order],kind='stable')]
  while len(order):
   j=order[0];kept.append(j);other=order[1:]
   lo=np.maximum(boxes[j,:2],boxes[other,:2]);hi=np.minimum(boxes[j,2:],boxes[other,2:]);inter=np.prod(np.maximum(hi-lo,0),axis=1)
   areas=np.prod(boxes[other,2:]-boxes[other,:2],axis=1);area=np.prod(boxes[j,2:]-boxes[j,:2]);overlap=inter/(areas+area-inter+1e-9);order=other[overlap<.45]
 kept=sorted(kept,key=lambda j:float(s[j]),reverse=True)[:100]
 return [{'label':LABELS[int(c[j])],'score':float(s[j]),'box_xyxy':boxes[j].tolist()} for j in kept]

def metrics(count):
 i,u,p,g,e,n=count
 return {'iou':i/u if u else 1.,'dice':2*i/(p+g) if p+g else 1.,'precision':i/p if p else 1.,'recall':i/g if g else 1.,'pixel_accuracy':e/n if n else None,'counts':count}

report={'images':912,'weights_sha256':sha(ROOT/'runs/yolo_total100/yolo11_multitask.pt'),'onnx_sha256':{},'protocol':{'sizes_width_height':[[384,384],[512,384]],'detection_confidences':THRESHOLDS,'nms_iou':.45,'max_predictions':100,'coco_maxDets':100,'resize':'PIL RGB bilinear direct resize; /255','line':'sigmoid probabilities bilinear resized to original image with torch align_corners=False, then >0.5; original GT','device':'CPU FP32'},'results':{}}
for w,h in [(384,384),(512,384)]:
 name=f'{w}x{h}';model=OUT/('yolo_384x384.onnx' if w==384 else 'yolo_512x384_verified.onnx'); report['onnx_sha256'][name]=sha(model)
 opts=ort.SessionOptions();opts.intra_op_num_threads=4;sess=ort.InferenceSession(str(model),sess_options=opts,providers=['CPUExecutionProvider'])
 folder=OUT/name;folder.mkdir(exist_ok=True)
 for index,(sub,im) in enumerate(manifest):
  dest=folder/(sub.replace('/','__')+'__'+Path(im['file_name']).stem+'.json')
  if dest.exists():continue
  base,coco=cohorts[sub];path=base/im['file_name'];image=Image.open(path).convert('RGB');assert image.size==(im['width'],im['height'])
  a=np.ascontiguousarray(np.array(image.resize((w,h),Image.Resampling.BILINEAR)).transpose(2,0,1)[None]);det,seg=sess.run(None,{sess.get_inputs()[0].name:a.astype('float32')/255})
  assert seg.shape==(1,1,h,w)
  ds=decode(det[0],image.size,w,h);record={'image':sub+'/'+im['file_name'],'size':[w,h],'input_sha256':hashlib.sha256(a.tobytes()).hexdigest(),'detections':ds,'segmentation':None}
  if im.get('line_mask'):
   gt=np.array(Image.open(base/im['line_mask']).convert('L'))>127
   prob=torch.from_numpy(seg).sigmoid(); pred=F.interpolate(prob,size=(im['height'],im['width']),mode='bilinear',align_corners=False)[0,0].numpy()>.5
   count=[int((pred&gt).sum()),int((pred|gt).sum()),int(pred.sum()),int(gt.sum()),int((pred==gt).sum()),int(gt.size)]
   record['segmentation']=metrics(count)
   Image.fromarray((seg[0,0]>0).astype('uint8')*255).save(dest.with_suffix('.png'))
  tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(record));tmp.replace(dest)
  (OUT/'state.json').write_text(json.dumps({'phase':'PC controlled inference','size':name,'completed':index+1,'total':912,'current_file':record['image']}))
  if (index+1)%32==0: print(name,index+1,'/912',flush=True)
 report['results'][name]={}
 for sub,(base,coco) in cohorts.items():
  ims=coco.dataset['images'];cats={x['name'].lower():x['id'] for x in coco.dataset['categories']};records=[json.loads((folder/(sub.replace('/','__')+'__'+Path(im['file_name']).stem+'.json')).read_text()) for im in ims]
  counts=np.zeros(6,dtype='int64')
  for r in records:
   if r['segmentation']:counts+=r['segmentation']['counts']
  row={'images':len(ims),'segmentation':metrics(counts.tolist()) if counts[-1] else None,'detection':{}}
  for threshold in THRESHOLDS:
   pred=[]
   for im,r in zip(ims,records):
    for d in r['detections']:
     if d['score']<threshold or d['label'] not in cats:continue
     x1,y1,x2,y2=d['box_xyxy'];pred.append({'image_id':im['id'],'category_id':cats[d['label']],'score':d['score'],'bbox':[x1,y1,x2-x1,y2-y1]})
   ev=COCOeval(coco,coco.loadRes(pred),'bbox');ev.evaluate();ev.accumulate();ev.summarize()
   per_class={}
   for k,cat_id in enumerate(ev.params.catIds):
    ar=ev.eval['precision'][:,:,k,0,2];v=ar[ar>-1];label=next(x['name'].lower() for x in coco.dataset['categories'] if x['id']==cat_id);per_class[label]=float(v.mean()) if v.size else None
   row['detection'][str(threshold)]={'map_50_95':float(ev.stats[0]),'ap50':float(ev.stats[1]),'ap75':float(ev.stats[2]),'ar100':float(ev.stats[8]),'per_class_ap':per_class,'predictions':len(pred)}
  report['results'][name][sub]=row
 (OUT/'results.json').write_text(json.dumps(report,indent=2))
(OUT/'state.json').write_text(json.dumps({'phase':'complete','sizes':2,'images_per_size':912}));print('CONTROLLED EVALUATION COMPLETE',flush=True)
