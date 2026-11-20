import argparse,hashlib,json,time,sys
from pathlib import Path
from mpremote.transport_serial import SerialTransport
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'runs/full_eval_512x384'
p=argparse.ArgumentParser(); p.add_argument('--limit',type=int); args=p.parse_args()
items=json.loads((OUT/'manifest.json').read_text()); state=json.loads((OUT/'state.json').read_text())
state.update(run_started_at=time.time(),run_started_completed=len(state['completed']),error='')
def save(**kw):
 state.update(kw); t=OUT/'state.tmp'; t.write_text(json.dumps(state,indent=2)); t.replace(OUT/'state.json')
def exact(n):
 b=bytearray()
 while len(b)<n:
  x=tr.serial.read(n-len(b))
  if not x: raise TimeoutError('serial payload '+str(len(b))+'/'+str(n))
  b.extend(x)
 return bytes(b)
def line():
 b=tr.serial.readline()
 if not b: raise TimeoutError('serial line')
 return b.decode(errors='replace').strip()
tr=SerialTransport('/dev/ttyACM0',timeout=30)
try:
 tr.enter_raw_repl()
 check="import os,hashlib,ubinascii\ns=os.statvfs('/sdcard'); print('SPACE',s); assert s[0]*s[4]>2000000\nh=hashlib.sha256()\nf=open('/sdcard/yolo11_multitask_512x384_uint8_nchw.kmodel','rb')\nwhile True:\n b=f.read(4096)\n if not b: break\n h.update(b)\nf.close()\nx=ubinascii.hexlify(h.digest()).decode(); print('MODEL_SHA',x); assert x=='d2a92203de7313577d56bcfa1cb5c66e6b77238e3e1bb8f68ff2fd7131da049c'"
 print(tr.exec(check).decode(),flush=True)
 source=(ROOT/'yolo/canmv_batch_infer.py').read_text().split('def main():')[0].replace('H, W = 288, 384','H, W = 384, 512')
 source+='\n'+(OUT/'scripts/canmv_stream.py').read_text()
 tr.exec_raw_no_follow(source)
 first=line(); assert first=='READY512',first
 done=set(state['completed']); count=0
 for i,item in enumerate(items):
  if item['key'] in done: continue
  if args.limit and count>=args.limit: break
  save(phase='uploading prepared 512x384 input',current_file=item['key'],active_batch=i//16,batch_completed=i%16,batch_total=min(16,len(items)-16*(i//16)))
  raw=Path(item['input']).read_bytes(); assert hashlib.sha256(raw).hexdigest()==item['sha256']
  tr.serial.write((str(len(raw))+'\n').encode())
  for start in range(0,len(raw),4096):
   
   for small in range(start,min(start+4096,len(raw)),256):
    tr.serial.write(raw[small:small+256]); time.sleep(.01)
   ack=exact(1)
   if ack!=b'A': raise RuntimeError('input ACK '+repr(ack))
  save(phase='K230 inference and result download')
  header=line().split(); assert header[0]=='RESULT',header
  jb=exact(int(header[1])); mask=exact(int(header[2])); assert len(mask)==24576
  assert hashlib.sha256(jb+mask).hexdigest()==header[3]
  record=json.loads(jb); assert record['input_sha256']==item['sha256']; assert line()=='END512'
  folder=OUT/('batch_%04d'%(i//16)); folder.mkdir(exist_ok=True); stem=Path(item['image']).stem
  (folder/(stem+'.mask')).write_bytes(mask); (folder/(stem+'.json')).write_text(json.dumps(record))
  done.add(item['key']); count+=1
  save(completed=sorted(done),phase='checkpoint saved',last_batch=i//16,batch_completed=i%16+1)
  print('K230',len(done),'/',len(items),item['key'],flush=True)
 tr.serial.write(b'STOP\n'); assert line()=='STOPPED512'; stdout,err=tr.follow(30); assert not err,err
 print(tr.exec("import nncase_runtime as nn; k=nn.kpu(); k.load_kmodel('/sdcard/yolo11_multitask_384x288_uint8_nchw.kmodel'); print('BASELINE_LOAD_OK'); k.__del__(); nn.shrink_memory_pool()").decode(),flush=True)
 save(phase='complete' if len(done)==len(items) else 'paused after validation')
except BaseException as e:
 save(phase='error',error=repr(e)); raise
finally:
 tr.close()
