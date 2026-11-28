"""Real trained smoke checkpoints, isolated from the production dashboard."""
from pathlib import Path
import json
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
paths={'verifier':str(ROOT/'data/checkpoints/smoke-verifier-claims/checkpoint-2'),
       'localizer':str(ROOT/'data/checkpoints/smoke-localizer/checkpoint-2'),
       'repair':str(ROOT/'data/checkpoints/smoke-repair/checkpoint-3')}
claim='The library closes at 8 PM.'
request={'model_directory':paths,'claims':[{'text':claim,'start':0,'end':len(claim),'evidence':'The library closes at 6 PM.'}]}
start=time.perf_counter()
process=subprocess.run([sys.executable,str(ROOT/'scripts/custom_infer.py')],input=json.dumps(request),
    encoding='utf-8',text=True,capture_output=True,timeout=600)
if process.returncode:print(process.stderr[-3000:]);raise SystemExit(process.returncode)
result=json.loads(process.stdout)
for record in result:
    for span in record['spans']:assert claim[span['start']:span['end']]==span['text']
report={'smoke_only':True,'quality_evaluation':False,'seconds':time.perf_counter()-start,'results':result}
(ROOT/'data/reports/custom_pipeline_smoke.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=True,indent=2))
