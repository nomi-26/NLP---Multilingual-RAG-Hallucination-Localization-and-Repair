"""Sequential real-data CPU pilot; never promotes unvalidated weights."""
from pathlib import Path
import subprocess
import sys
import json
ROOT=Path(__file__).resolve().parents[1]
base=[sys.executable,str(ROOT/'scripts/train_engine.py'),'--pilot','--tune','last_layer','--max-length','128','--batch-size','1','--save-every','32']
jobs=[('verifier-nli',['--task','verifier','--stage','nli','--steps','64']),
      ('verifier',['--task','verifier','--stage','claims','--skip-validation','--init-checkpoint',str(ROOT/'data/checkpoints/pilot-verifier-nli/checkpoint-64')]),
      ('localizer',['--task','localizer','--stage','claims','--steps','96']),
      ('repair',['--task','repair','--stage','claims','--skip-validation'])]
report={}
for name,args in jobs:
    out=ROOT/'data/checkpoints'/('pilot-'+name)
    log=ROOT/'logs'/('train-pilot-'+name+'.log');log.parent.mkdir(exist_ok=True)
    print('Training '+name,flush=True)
    with log.open('w',encoding='utf-8') as f:
        result=subprocess.run(base+args+['--output',str(out)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    report[name]={'exit_code':result.returncode,'log':str(log)}
    (ROOT/'data/reports/cpu_pilot_training.json').write_text(json.dumps(report,indent=2))
    if result.returncode:raise SystemExit('Training failed: '+str(log))
    print('Completed '+name,flush=True)
