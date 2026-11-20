import json,sys,time
from pathlib import Path
import numpy as np
import onnxruntime as ort
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'runs/full_eval_512x384'
sys.path.insert(0,str(ROOT/'yolo')); import compare_original_optimized as common
common.W,common.H=512,384
options=ort.SessionOptions(); options.intra_op_num_threads=4
sess=ort.InferenceSession(str(ROOT/'runs/optimized/yolo11_multitask_512x384.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
items=json.loads((OUT/'manifest.json').read_text())
for i,item in enumerate(items):
 folder=OUT/'pc'/('batch_%04d'%(i//16)); folder.mkdir(parents=True,exist_ok=True)
 stem=Path(item['image']).stem; dest=folder/(stem+'.json'); maskfile=folder/(stem+'.mask')
 if dest.exists() and maskfile.exists(): continue
 raw=np.fromfile(item['input'],dtype='uint8').reshape(1,3,384,512)
 det,seg=sess.run(None,{sess.get_inputs()[0].name:raw.astype('float32')/255})
 ds=common.decode(det[0],(512,384)); mask=seg[0,0]>0
 np.packbits(mask.ravel(),bitorder='little').tofile(maskfile)
 record={'width':512,'height':384,'input_sha256':item['sha256'],'detections':[{'label':common.LABELS[c],'score':s,'box_xyxy':b.tolist()} for c,s,b in ds],'mask_positive':int(mask.sum())}
 dest.write_text(json.dumps(record))
 (OUT/'pc_state.json').write_text(json.dumps({'total':len(items),'completed':i+1,'current_file':item['key']}))
 if (i+1)%16==0: print('PC',i+1,'/',len(items),flush=True)
print('PC COMPLETE',len(items),flush=True)
