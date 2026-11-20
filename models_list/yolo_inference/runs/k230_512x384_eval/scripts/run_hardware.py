"""Finite serial test; invoke only with single-command sandbox escalation."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'runs/k230_512x384_eval'
MP = '/home/sunteng/.local/bin/mpremote'
LOG = OUT / 'logs/hardware_session.log'

def mp(*args, timeout=900):
    with LOG.open('a') as log:
        log.write('\nCOMMAND ' + repr(args) + '\n'); log.flush()
        p = subprocess.run([MP, 'connect', '/dev/ttyACM0', *args], stdout=log,
                           stderr=subprocess.STDOUT, timeout=timeout)
    if p.returncode:
        raise RuntimeError('Serial command failed; see ' + str(LOG))

def upload(local, remote):
    print('UPLOAD', local.name, flush=True)
    mp('fs', 'cp', str(local), ':' + remote)

def main():
    model = ROOT / 'runs/optimized/yolo11_multitask_512x384_uint8_nchw.kmodel'
    expected = 'd2a92203de7313577d56bcfa1cb5c66e6b77238e3e1bb8f68ff2fd7131da049c'
    assert hashlib.sha256(model.read_bytes()).hexdigest() == expected
    remote = '/sdcard/' + model.name
    mp('exec', "import os; s=os.statvfs('/sdcard'); print('STATVFS',s); assert s[0]*s[4]>12000000")
    upload(model, remote)
    code = "import os,hashlib,ubinascii\n"
    for name, sha in [('512x384', expected), ('384x288','591092f2a4a7a783dd4eb4cd982ec3ba80173f5edf6b9d0b9d96022f70ffff94')]:
        code += "p='/sdcard/yolo11_multitask_%s_uint8_nchw.kmodel'\nh=hashlib.sha256()\nf=open(p,'rb')\nwhile True:\n b=f.read(4096)\n if not b: break\n h.update(b)\nf.close()\nv=ubinascii.hexlify(h.digest()).decode()\nprint('MODEL',p,os.stat(p)[6],v)\nassert v=='%s'\n" % (name, sha)
    mp('exec', code)
    source = (OUT / 'scripts/canmv_exact_input.py').read_text()
    for w,h in [(512,384),(384,288)]:
        for dest in sorted((OUT/f'{w}x{h}').iterdir()):
            if not dest.is_dir(): continue
            print('EXACT',w,h,dest.name,flush=True)
            upload(dest/'input_uint8_nchw.bin','/sdcard/eval_512x384_input.bin')
            mp('exec', "W=%d\nH=%d\nKMODEL='/sdcard/yolo11_multitask_%dx%d_uint8_nchw.kmodel'\n" % (w,h,w,h) + source)
            for i,label in enumerate(['detections','seg_logits']):
                remote_out='/sdcard/eval_512x384_output_%d.bin'%i
                local=dest/f'k230_{label}.bin'
                mp('fs','cp',':'+remote_out,str(local))
                expected_bytes=4*(7*((w//8)*(h//8)+(w//16)*(h//16)+(w//32)*(h//32)) if i==0 else w*h)
                assert local.stat().st_size==expected_bytes
                mp('exec', 'import os; os.remove('+repr(remote_out)+')')
    print('EXACT TESTS COMPLETE',flush=True)

if __name__=='__main__':
    main()
