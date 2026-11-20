import hashlib,json,time
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'runs/full_eval_512x384'
items=[]
for sub in ['lack-of-robot','robot-only/test']:
 base=ROOT/'data/torso21_combined/test'/sub
 data=json.loads((base/'_annotations.coco.json').read_text())
 for im in sorted(data['images'],key=lambda x:x['file_name']):
  path=base/im['file_name']; key=sub+'/'+im['file_name']; folder=OUT/'inputs'/sub; folder.mkdir(parents=True,exist_ok=True)
  png=folder/(path.stem+'.png'); raw=folder/(path.stem+'.bin')
  pic=Image.open(path).convert('RGB').resize((512,384),Image.Resampling.BILINEAR)
  pic.save(png); a=np.ascontiguousarray(np.array(pic).transpose(2,0,1)[None]); a.tofile(raw)
  items.append({'key':key,'image':str(path),'png':str(png),'input':str(raw),'sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),'width':512,'height':384})
  if len(items)%50==0: print('PREPARED',len(items),flush=True)
(OUT/'manifest.json').write_text(json.dumps(items,indent=2))
state={'total':len(items),'completed':[],'started_at':time.time(),'phase':'512x384 inputs prepared','batch_size':16,'resolution':[512,384]}
if not (OUT/'state.json').exists(): (OUT/'state.json').write_text(json.dumps(state,indent=2))
print('PREPARED ALL',len(items),flush=True)
