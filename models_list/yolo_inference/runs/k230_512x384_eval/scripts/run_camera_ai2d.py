"""Finite camera and JPEG tests; single-command serial escalation required."""
import json
from run_hardware import ROOT, OUT, mp, upload

def main():
    mp('fs','cp',':/sdcard/libs/PipeLine.py',str(OUT/'logs/board_PipeLine.py'))
    source=(OUT/'scripts/canmv_camera_benchmark_512x384.py').read_text()
    for w,h in [(512,384),(384,288)]:
        print('CAMERA',w,h,flush=True)
        mp('exec','W=%d\nH=%d\n'%(w,h)+source,timeout=300)
    report=json.loads((OUT/'pc_simulator_results.json').read_text())
    for row in report['samples']:
        if row['size']!='512x384': continue
        from pathlib import Path
        path=Path(row['image']); dest=OUT/'512x384'/path.stem
        print('AI2D',path.name,flush=True)
        upload(path,'/sdcard/eval_512x384_source.jpg')
        mp('run',str(OUT/'scripts/canmv_ai2d_input.py'))
        mp('fs','cp',':/sdcard/eval_512x384_ai2d.bin',str(dest/'ai2d_input_uint8_nchw.bin'))
        assert (dest/'ai2d_input_uint8_nchw.bin').stat().st_size==3*512*384
        mp('exec',"import os; os.rename('/sdcard/eval_512x384_ai2d.bin','/sdcard/eval_512x384_input.bin')")
        mp('run',str(OUT/'scripts/canmv_exact_input.py'))
        for i,label in enumerate(['detections','seg_logits']):
            remote='/sdcard/eval_512x384_output_%d.bin'%i
            mp('fs','cp',':'+remote,str(dest/f'k230_ai2d_{label}.bin'))
            mp('exec','import os; os.remove('+repr(remote)+')')
    # Confirm the baseline still loads, without modifying startup files.
    mp('exec',"import nncase_runtime as nn; k=nn.kpu(); k.load_kmodel('/sdcard/yolo11_multitask_384x288_uint8_nchw.kmodel'); print('BASELINE_LOAD_OK',k.inputs_size(),k.outputs_size()); k.__del__(); nn.shrink_memory_pool()")
    print('CAMERA AND AI2D COMPLETE',flush=True)

if __name__=='__main__':
    main()
