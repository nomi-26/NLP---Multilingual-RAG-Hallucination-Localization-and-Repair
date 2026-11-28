"""Authored diagnostic only: not independent held-out evaluation."""
from pathlib import Path
import json
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
claims=[{'text':'The library closes at 8 PM.','evidence':'The library closes at 6 PM.'},
        {'text':'The library closes at 6 PM.','evidence':'The library closes at 6 PM.'}]
for claim in claims:claim.update(start=0,end=len(claim['text']))
start=time.perf_counter()
process=subprocess.run([sys.executable,str(ROOT/'scripts/custom_infer.py')],
    input=json.dumps({'claims':claims}),encoding='utf-8',text=True,capture_output=True,timeout=900)
if process.returncode:raise RuntimeError(process.stderr[-2000:])
result=json.loads(process.stdout)
for claim in result:
    for span in claim['spans']:assert claim['text'][span['start']:span['end']]==span['text']
report={'test':'authored diagnostic, real CPU inference','independent_evaluation':False,
        'seconds':time.perf_counter()-start,'expected_verdicts':['contradicted','supported'],
        'actual_verdicts':[r['verdict'] for r in result],'results':result}
report['verdicts_match']=report['expected_verdicts']==report['actual_verdicts']
(ROOT/'data/reports/cpu_pilot_diagnostic.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=True,indent=2))
