"""Finish hardware evaluation and generate the full comparison automatically."""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'runs/full_eval_512x384'
job=OUT/'scripts/run_full_eval_512.py'
def phase(name,**kw):
 p=OUT/'state.json'; s=json.loads(p.read_text()); s.update(phase=name,**kw)
 t=OUT/'state.tmp'; t.write_text(json.dumps(s,indent=2));t.replace(p)
r=subprocess.run([sys.executable,str(job)])
if r.returncode: sys.exit(r.returncode)
phase('generating full PC/K230 comparison')
r=subprocess.run([str(ROOT/'.conda/yolo11-mtl/bin/python'),str(OUT/'scripts/compare_full.py')])
if r.returncode:
 phase('comparison failed',error='see full_eval.log'); sys.exit(r.returncode)
phase('all 912 hardware/PC comparisons complete',comparison_complete=True,finished_at=time.time(),error='')
print('FULL COMPARISON COMPLETE',flush=True)
