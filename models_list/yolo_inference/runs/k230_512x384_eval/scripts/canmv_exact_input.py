"""Run one host-prepared RGB bilinear uint8 NCHW input, then remove it.
Upload only one input at a time. Retrieve output files before the next run.
This isolates KPU differences from PIL versus AI2D resize differences.
"""
import os, gc, time, hashlib, ubinascii
import ulab.numpy as np
import nncase_runtime as nn
W=globals().get('W',512)
H=globals().get('H',384)
KMODEL=globals().get('KMODEL','/sdcard/yolo11_multitask_512x384_uint8_nchw.kmodel')
INPUT='/sdcard/eval_512x384_input.bin'
PREFIX='/sdcard/eval_512x384'
kpu=nn.kpu()
try:
    kpu.load_kmodel(KMODEL)
    with open(INPUT,'rb') as f:
        raw=f.read()
    if len(raw)!=3*H*W:
        raise ValueError('unexpected input byte count')
    a=np.frombuffer(raw,dtype=np.uint8).reshape((1,3,H,W))
    print('INPUT',a.shape,a.dtype,'SHA256',ubinascii.hexlify(hashlib.sha256(raw).digest()).decode())
    print('MODEL_IO_COUNT',kpu.inputs_size(),kpu.outputs_size())
    tensor=nn.from_numpy(a)
    kpu.set_input_tensor(0,tensor)
    kpu.run()
    for i in range(kpu.outputs_size()):
        out=kpu.get_output_tensor(i).to_numpy()
        print('OUTPUT',i,out.shape,out.dtype)
        with open(PREFIX+'_output_'+str(i)+'.bin','wb') as f:
            f.write(out.tobytes())
        del out
    print('DONE')
    os.remove(INPUT)
finally:
    kpu.__del__()
    gc.collect()
    nn.shrink_memory_pool()
