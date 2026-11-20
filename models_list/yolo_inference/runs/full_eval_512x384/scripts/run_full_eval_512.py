"""Resumable full evaluation, lossless compressed input via bounded raw-REPL commands."""
import argparse,base64,hashlib,json,time,zlib
from pathlib import Path
from mpremote.transport_serial import SerialTransport
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'runs/full_eval_512x384'
p=argparse.ArgumentParser(); p.add_argument('--limit',type=int); p.add_argument('--batch-size',type=int,default=16); args=p.parse_args()
items=json.loads((OUT/'manifest.json').read_text()); state=json.loads((OUT/'state.json').read_text())
state.update(run_started_at=time.time(),run_started_completed=len(state['completed']),error='')
def save(**kw):
 state.update(kw); t=OUT/'state.tmp'; t.write_text(json.dumps(state,indent=2)); t.replace(OUT/'state.json')
class PacedTransport(SerialTransport):
 def exec(self,command,data_consumer=None):
  result,error=self.exec_raw(command,timeout=60,data_consumer=data_consumer)
  if error: raise RuntimeError("Board error: "+error.decode(errors="replace"))
  return result
 def exec_raw_no_follow(self,command):
  if self.use_raw_paste: return super().exec_raw_no_follow(command)
  data=self.read_until(1,b'>')
  if not data.endswith(b'>'): raise RuntimeError('raw prompt missing')
  command=command.encode() if isinstance(command,str) else command
  for i in range(0,len(command),256):
   self.serial.write(command[i:i+256]); time.sleep(.01)
  self.serial.write(b'\x04')
  response=self.serial.read(2)
  if response!=b'OK': raise RuntimeError('raw command ack '+repr(response))
tr=PacedTransport('/dev/ttyACM0',timeout=30)
try:
 tr.enter_raw_repl()
 tr.use_raw_paste=True
 check="import os,hashlib,ubinascii\ns=os.statvfs('/sdcard'); print('SPACE',s); assert s[0]*s[4]>2000000\nh=hashlib.sha256()\nf=open('/sdcard/yolo11_multitask_512x384_uint8_nchw.kmodel','rb')\nwhile True:\n b=f.read(4096)\n if not b: break\n h.update(b)\nf.close()\nx=ubinascii.hexlify(h.digest()).decode(); print('MODEL_SHA',x); assert x=='d2a92203de7313577d56bcfa1cb5c66e6b77238e3e1bb8f68ff2fd7131da049c'"
 print(tr.exec(check).decode(),flush=True); print('RAW_PASTE',tr.use_raw_paste,flush=True)
 source=(ROOT/'yolo/canmv_batch_infer.py').read_text().split('def main():')[0].replace('H, W = 288, 384','H, W = 384, 512')
 source+='\nimport deflate,hashlib,ubinascii\nkpu=nn.kpu(); kpu.load_kmodel("/sdcard/yolo11_multitask_512x384_uint8_nchw.kmodel")\n'
 tr.exec(source)
 done=set(state['completed']); count=0
 pending=[]
 for i,item in enumerate(items):
  folder=OUT/('batch_%04d'%(i//16)); stem=Path(item['image']).stem
  if item['key'] in done:
   assert (folder/(stem+'.mask')).stat().st_size==24576
   assert json.loads((folder/(stem+'.json')).read_text())['input_sha256']==item['sha256']
  else: pending.append((i,item))
 if args.limit: pending=pending[:args.limit]
 assert 1<=args.batch_size<=16
 tr.exec("D='/sdcard/eval_full512_batch'\nif 'eval_full512_batch' not in os.listdir('/sdcard'): os.mkdir(D)")
 for offset in range(0,len(pending),args.batch_size):
  batch=pending[offset:offset+args.batch_size]; t0=time.time(); payloads=[]
  for i,item in batch:
   raw=Path(item['input']).read_bytes(); assert hashlib.sha256(raw).hexdigest()==item['sha256']
   payloads.append(zlib.compress(raw,3))
  needed=sum(map(len,payloads))+len(batch)*30000+2000000
  tr.exec("v=os.statvfs('/sdcard'); assert v[0]*v[4]>"+str(needed))
  save(phase='uploading 16-image batch',active_batch=str(batch[0][0]+1)+'-'+str(batch[-1][0]+1),batch_size=args.batch_size,batch_completed=0,batch_total=len(batch),batch_uploaded=0)
  for n,((i,item),data) in enumerate(zip(batch,payloads),1):
   save(current_file=item['key'],batch_uploaded=n-1)
   tr.exec("f=open(D+'/%d.z','wb'); w=f.write"%i)
   for start in range(0,len(data),3072):
    tr.exec('w(ubinascii.a2b_base64('+repr(base64.b64encode(data[start:start+3072]))+'))')
   tr.exec('f.close()')
   save(batch_uploaded=n)
   print('BATCH_UPLOAD',n,'/',len(batch),item['key'],flush=True)
  del payloads
  save(phase='K230 batch inference',current_file=str(len(batch))+' uploaded inputs; sequential KPU inference')
  expected=[(i,item['sha256']) for i,item in batch]
  code="EXPECTED="+repr(expected)+"\n"+(OUT/'scripts/canmv_batch16.py').read_text()
  print(tr.exec(code).decode(),flush=True)
  save(phase='downloading complete batch')
  download="""for idx,expected_sha in EXPECTED:
 jb=open(D+'/'+str(idx)+'.json','rb').read()
 mask=open(D+'/'+str(idx)+'.mask','rb').read()
 h=hashlib.sha256(); h.update(jb); h.update(mask)
 print('ITEM '+str(idx))
 print(jb.decode())
 print(ubinascii.hexlify(h.digest()).decode())
 print(ubinascii.b2a_base64(mask).decode().strip())
 del jb,mask,h
 gc.collect()
"""
  reply=tr.exec(download).decode().splitlines()
  assert len(reply)==4*len(batch),('incomplete batch reply',len(reply))
  validated=[]
  for n,(i,item) in enumerate(batch):
   header,jb,sha,encoded=reply[n*4:n*4+4]
   assert header=='ITEM '+str(i)
   mask=base64.b64decode(encoded); assert len(mask)==24576
   assert hashlib.sha256(jb.encode()+mask).hexdigest()==sha
   record=json.loads(jb); assert record['input_sha256']==item['sha256']
   assert record['width']==512 and record['height']==384
   validated.append((i,item,record,mask))
  for i,item,record,mask in validated:
   folder=OUT/('batch_%04d'%(i//16)); folder.mkdir(exist_ok=True); stem=Path(item['image']).stem
   for suffix,content in [('.mask',mask),('.json',json.dumps(record).encode())]:
    dest=folder/(stem+suffix); tmp=dest.with_suffix(suffix+'.tmp');tmp.write_bytes(content);tmp.replace(dest)
   done.add(item['key'])
  count+=len(batch)
  save(completed=sorted(done),phase='batch checkpoint saved',last_batch=batch[-1][0]//16,batch_completed=len(batch))
  tr.exec("for idx,_ in EXPECTED:\n for suffix in ('.json','.mask'):\n  os.remove(D+'/'+str(idx)+suffix)")
  print('BATCH_COMPLETE',len(batch),'K230',len(done),'/',len(items),'seconds',round(time.time()-t0,2),flush=True)
 tr.exec('kpu.__del__(); gc.collect(); nn.shrink_memory_pool()')
 print(tr.exec("k=nn.kpu(); k.load_kmodel('/sdcard/yolo11_multitask_384x288_uint8_nchw.kmodel'); print('BASELINE_LOAD_OK'); k.__del__(); nn.shrink_memory_pool()").decode(),flush=True)
 save(phase='complete' if len(done)==len(items) else 'paused after validation')
except BaseException as e:
 save(phase='error',error=repr(e)); raise
finally:
 tr.close()
