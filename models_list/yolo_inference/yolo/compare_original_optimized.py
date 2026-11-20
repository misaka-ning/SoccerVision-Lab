"""Compare the optimized 384x288 model on the original image (PC vs K230)."""
from pathlib import Path
import json
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'runs/canmv_original_optimized'; OUT.mkdir(parents=True,exist_ok=True)
IMAGE=ROOT/'data/torso21_combined/test/lack-of-robot/hust__valid__2077.jpg'; GT_MASK=ROOT/'data/torso21_combined/test/lack-of-robot/line_masks/hust__valid__2077.png'
ONNX=ROOT/'runs/optimized/yolo11_multitask_384x288.onnx'; KDET=OUT/'k230_detections.bin'; KSEG=OUT/'k230_seg_logits.bin'; H,W=288,384; LABELS=('ball','robot','goalpost')

def iou(a,b):
 x1,y1=max(a[0],b[0]),max(a[1],b[1]); x2,y2=min(a[2],b[2]),min(a[3],b[3]); inter=max(0,x2-x1)*max(0,y2-y1); aa=(a[2]-a[0])*(a[3]-a[1]); ab=(b[2]-b[0])*(b[3]-b[1]); return inter/(aa+ab-inter+1e-9)
def decode(d,size):
 sx,sy=size[0]/W,size[1]/H; c=[]
 for i in range(d.shape[1]):
  cl=int(np.argmax(d[4:,i])); sc=float(d[4+cl,i])
  if sc<.25: continue
  cx,cy,bw,bh=d[:4,i]*[sx,sy,sx,sy]; c.append((cl,sc,np.array([max(0,cx-bw/2),max(0,cy-bh/2),min(size[0],cx+bw/2),min(size[1],cy+bh/2)])))
 k=[]
 for cl in range(3):
  z=sorted([x for x in c if x[0]==cl],key=lambda x:x[1],reverse=True)
  while z:
   q=z.pop(0); k.append(q); z=[x for x in z if iou(q[2],x[2])<.45]
 return sorted(k,key=lambda x:x[1],reverse=True)[:50]
def gt_boxes():
 d=json.loads((IMAGE.parent/'_annotations.coco.json').read_text()); cats={x['id']:x['name'].lower() for x in d['categories']}; im=next(x for x in d['images'] if x['file_name']==IMAGE.name); out=[]
 for a in d['annotations']:
  if a['image_id']!=im['id']: continue
  n=cats[a['category_id']]; x,y,w,h=a['bbox']; out.append((LABELS.index(n),np.array([x,y,x+w,y+h],dtype=np.float32)))
 return out
def det_metrics(pred,gt):
 used=set(); m=[]
 for cl,sc,b in sorted(pred,key=lambda x:x[1],reverse=True):
  q=[(iou(b,g),j) for j,(gc,g) in enumerate(gt) if gc==cl and j not in used]
  if q:
   v,j=max(q)
   if v>=.5: used.add(j); m.append((cl,sc,v))
 tp=len(m); fp=len(pred)-tp; fn=len(gt)-tp; p=tp/(tp+fp) if tp+fp else 1; r=tp/(tp+fn) if tp+fn else 1
 return {'tp':tp,'fp':fp,'fn':fn,'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0,'matches':[{'label':LABELS[c],'score':s,'iou':v} for c,s,v in m]}
def seg_metrics(pred,gt):
 g=np.asarray(Image.open(GT_MASK).resize((W,H),Image.Resampling.NEAREST))>127; p=pred>0; inter=np.logical_and(p,g).sum(); union=np.logical_or(p,g).sum(); return {'pred_positive':int(p.sum()),'gt_positive':int(g.sum()),'iou':float(inter/union),'dice':float(2*inter/(p.sum()+g.sum())),'pixel_accuracy':float(np.mean(p==g))}
def render(title,boxes,mask,path,gt=False):
 im=Image.open(IMAGE).convert('RGB'); w,h=im.size; m=Image.fromarray((mask.astype(np.uint8)*255)).resize((w,h),Image.Resampling.NEAREST); ov=Image.new('RGBA',(w,h),(0,220,255,0)); ov.putalpha(m.point(lambda x:int(x*.38))); im=Image.alpha_composite(im.convert('RGBA'),ov); dr=ImageDraw.Draw(im); f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',72)
 for cl,sc,b in boxes:
  q=[int(round(v)) for v in b]; col=(0,180,0) if gt else ((255,50,50),(50,255,50),(50,120,255))[cl]; txt=LABELS[cl] if gt else '%s %.3f'%(LABELS[cl],sc); dr.rectangle(q,outline=col,width=16); y=max(112,q[1]-86); bb=dr.textbbox((q[0],y),txt,font=f); dr.rectangle((bb[0]-8,bb[1]-4,bb[2]+8,bb[3]+4),fill=(255,255,255,220)); dr.text((q[0],y),txt,fill=col,font=f)
 ft=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',58); dr.rectangle((0,0,w,108),fill=(255,255,255,235)); dr.text((24,18),title,fill=(0,0,0),font=ft); im.convert('RGB').save(path,quality=95,subsampling=0)
def main():
 im=Image.open(IMAGE).convert('RGB'); x=np.asarray(im.resize((W,H),Image.Resampling.BILINEAR),dtype=np.float32).transpose(2,0,1)[None]/255.; y=ort.InferenceSession(str(ONNX),providers=['CPUExecutionProvider']).run(None,{'images':x}); pc_d,pc_s=y[0][0],y[1][0,0]; k_d=np.fromfile(KDET,dtype=np.float32).reshape(1,7,2268)[0]; k_s=np.fromfile(KSEG,dtype=np.float32).reshape(1,1,H,W)[0,0]; gt=gt_boxes(); pc=decode(pc_d,im.size); kk=decode(k_d,im.size); report={'image':str(IMAGE),'model_input':[W,H],'ground_truth':[{'label':LABELS[c],'box_xyxy':b.tolist()} for c,b in gt],'pc':{'detections':[{'label':LABELS[c],'score':s,'box_xyxy':b.tolist()} for c,s,b in pc],'detection_metrics':det_metrics(pc,gt),'segmentation_metrics':seg_metrics(pc_s,GT_MASK)},'k230':{'detections':[{'label':LABELS[c],'score':s,'box_xyxy':b.tolist()} for c,s,b in kk],'detection_metrics':det_metrics(kk,gt),'segmentation_metrics':seg_metrics(k_s,GT_MASK)}}; (OUT/'comparison.json').write_text(json.dumps(report,indent=2)); render('Ground truth | green boxes + cyan line mask',[(c,1,b) for c,b in gt],np.asarray(Image.open(GT_MASK).resize((W,H),Image.Resampling.NEAREST))>127,OUT/'gt.jpg',True); render('PC original weights | 384x288 detection + segmentation',pc,pc_s>0,OUT/'pc.jpg'); render('K230 KModel | 384x288 detection + segmentation',kk,k_s>0,OUT/'k230.jpg'); panels=[Image.open(OUT/x).convert('RGB') for x in ('gt.jpg','pc.jpg','k230.jpg')]; big=Image.new('RGB',(im.width*3,im.height),'white'); [big.paste(p,(i*im.width,0)) for i,p in enumerate(panels)]; big.save(OUT/'gt_pc_k230.jpg',quality=95,subsampling=0); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
