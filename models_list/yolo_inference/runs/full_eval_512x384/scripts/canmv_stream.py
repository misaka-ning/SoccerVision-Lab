# One prepared lossless uint8 NCHW input at a time; fixed binary framing.
import sys,micropython,hashlib,ubinascii
micropython.kbd_intr(-1)
kpu=nn.kpu()
try:
 kpu.load_kmodel('/sdcard/yolo11_multitask_512x384_uint8_nchw.kmodel')
 print('READY512')
 while True:
  line=sys.stdin.readline().strip()
  if line=='STOP': break
  size=int(line)
  if size!=589824: raise ValueError('input length')
  with open('/sdcard/eval_full512_input.bin','wb') as f:
   remaining=size
   while remaining:
    n=min(4096,remaining); b=bytearray(n); off=0
    while off<n:
     count=sys.stdin.buffer.readinto(memoryview(b)[off:])
     if count: off+=count
    f.write(b); remaining-=n
    sys.stdout.write('A')
  with open('/sdcard/eval_full512_input.bin','rb') as f: raw=f.read()
  sha=ubinascii.hexlify(hashlib.sha256(raw).digest()).decode()
  a=np.frombuffer(raw,dtype=np.uint8).reshape((1,3,384,512)); inp=nn.from_numpy(a)
  kpu.set_input_tensor(0,inp); kpu.run()
  det=kpu.get_output_tensor(0).to_numpy(); seg=kpu.get_output_tensor(1).to_numpy()
  boxes=decode(det[0],512,384); mask,positive=pack_mask(seg)
  record={'width':512,'height':384,'input_sha256':sha,'detections':[{'label':LABELS[c],'score':s,'box_xyxy':b} for c,s,b in boxes],'mask_positive':positive}
  jb=ujson.dumps(record).encode()
  h=hashlib.sha256(); h.update(jb); h.update(mask)
  print('RESULT',len(jb),len(mask),ubinascii.hexlify(h.digest()).decode())
  sys.stdout.buffer.write(jb)
  sys.stdout.buffer.write(mask)
  print('END512')
  os.remove('/sdcard/eval_full512_input.bin')
  del a,inp,raw,det,seg,mask,jb,record,boxes
  gc.collect()
 print('STOPPED512')
finally:
 kpu.__del__(); gc.collect(); nn.shrink_memory_pool(); micropython.kbd_intr(3)
