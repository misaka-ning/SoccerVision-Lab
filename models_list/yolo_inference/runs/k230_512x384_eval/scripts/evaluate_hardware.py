"""Evaluate saved hardware tensors, reusing PC/simulator outputs without inference."""
import ast
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'runs/k230_512x384_eval'
sys.path.insert(0,str(ROOT/'yolo'))
import compare_original_optimized as common

# Reuse the exact previously applied metric and panel definitions.
tree=ast.parse((OUT/'scripts/evaluate_pc_simulator.py').read_text())
for node in tree.body:
    if isinstance(node,ast.FunctionDef):
        exec(compile(ast.Module(body=[node],type_ignores=[]),'<shared evaluation>','exec'))

def compare(a,b):
    a=a.astype('float64').ravel(); b=b.astype('float64').ravel()
    return {'mae':float(np.abs(a-b).mean()),'max_abs':float(np.abs(a-b).max()),
            'cosine':float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12)),
            'exact_equal':bool(np.array_equal(a,b))}

report=json.loads((OUT/'pc_simulator_results.json').read_text())
report['status']='Hardware exact-input results; PC/simulator results reused'
for row in report['samples']:
    w,h=map(int,row['size'].split('x')); common.W,common.H=w,h
    path=Path(row['image']); dest=OUT/row['size']/path.stem
    im=Image.open(path).convert('RGB')
    det=np.fromfile(dest/'k230_detections.bin',dtype='<f4').reshape(1,7,-1)
    seg=np.fromfile(dest/'k230_seg_logits.bin',dtype='<f4').reshape(1,1,h,w)
    assert np.isfinite(det).all() and np.isfinite(seg).all()
    gt=[(common.LABELS.index(x['label']),np.array(x['box_xyxy'])) for x in row['ground_truth']]
    g=np.asarray(Image.open(row['segmentation_ground_truth']).convert('L').resize((w,h),Image.Resampling.NEAREST))>127 if row['segmentation_ground_truth'] else None
    ds=common.decode(det[0],im.size); mask=seg[0,0]>0
    row['k230']={'detections':[{'label':common.LABELS[c],'score':s,'box_xyxy':b.tolist()} for c,s,b in ds],
                 'detection_metrics':common.det_metrics(ds,gt),'segmentation_metrics':metrics(mask,g) if g is not None else None}
    for backend in ['pc','simulator']:
        row[backend+'_vs_k230']={label:compare(np.fromfile(dest/f'{backend}_{file}.bin',dtype='<f4'),a) for label,file,a in [('detections','detections',det),('segmentation','seg_logits',seg)]}
    Image.fromarray(mask.astype('uint8')*255).save(dest/'k230_mask.png')
    p=panel(im,ds,mask,'K230 '+row['size']); p.save(dest/'k230_overlay.jpg')
    panels=[Image.open(dest/'pc_overlay.jpg'),p,panel(im,[(c,1,b) for c,b in gt],g if g is not None else np.zeros((h,w),bool),'GT' if g is not None else 'GT boxes; white-line GT unavailable')]
    combined=Image.new('RGB',(1920,480))
    for i,p in enumerate(panels): combined.paste(p,(640*i,0))
    combined.save(dest/'pc_k230_gt.jpg')
    if (dest/'ai2d_input_uint8_nchw.bin').exists():
        a=np.fromfile(dest/'input_uint8_nchw.bin',dtype='uint8').astype('float64')
        b=np.fromfile(dest/'ai2d_input_uint8_nchw.bin',dtype='uint8').astype('float64')
        row['pil_vs_jpeg_ai2d_input']={**compare(a,b),'different_fraction':float(np.mean(a!=b)),
            'note':'Includes JPEG decoder and bilinear implementation differences; not KPU error'}
        ad=np.fromfile(dest/'k230_ai2d_detections.bin',dtype='<f4').reshape(1,7,-1)
        ase=np.fromfile(dest/'k230_ai2d_seg_logits.bin',dtype='<f4').reshape(1,1,h,w)
        ads=common.decode(ad[0],im.size); am=ase[0,0]>0
        row['k230_jpeg_ai2d']={'detections':[{'label':common.LABELS[c],'score':s,'box_xyxy':bb.tolist()} for c,s,bb in ads],
            'detection_metrics':common.det_metrics(ads,gt),'segmentation_metrics':metrics(am,g) if g is not None else None}
        Image.fromarray(am.astype('uint8')*255).save(dest/'k230_ai2d_mask.png')
        ap=panel(im,ads,am,'K230 JPEG + AI2D '+row['size']); ap.save(dest/'k230_ai2d_overlay.jpg')
        combined.paste(ap,(640,0)); combined.save(dest/'pc_k230_ai2d_gt.jpg')
    (dest/'hardware_results.json').write_text(json.dumps(row,indent=2))
(OUT/'hardware_results.json').write_text(json.dumps(report,indent=2))
print(json.dumps([{k:r[k] for k in ['size','k230','simulator_vs_k230']} for r in report['samples']],indent=2))
