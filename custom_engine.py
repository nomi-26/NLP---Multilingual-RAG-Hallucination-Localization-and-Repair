"""Custom pipeline orchestration; smoke weights are never promoted into the app."""
from pathlib import Path
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from runtime_resources import MODEL_LOCK
import generation

ROOT=Path(__file__).resolve().parent
MODELDIR=ROOT/'data/models/custom'

def status():
    problems=[]
    warnings=[]
    for task in ('verifier','localizer','repair'):
        path=MODELDIR/task/'training_manifest.json'
        if not path.exists():problems.append(task+': trained checkpoint missing');continue
        metadata=json.loads(path.read_text(encoding='utf-8'))
        if metadata.get('smoke_only',True):problems.append(task+': smoke checkpoint is not deployable')
        if not metadata.get('human_reviewed_count'):problems.append(task+': reviewed adaptation data missing')
        if not metadata.get('final_evaluation_completed'):
            if metadata.get('pilot_only') and metadata.get('experimental_use'):
                warnings.append(task+': CPU pilot, not independently evaluated')
            else:problems.append(task+': independent held-out evaluation missing')
    return {'ready':not problems,'problems':problems,'experimental':bool(warnings),'warnings':warnings}

def split_claims(draft):
    # Preserve exact offsets in the ORIGINAL draft; no reconstructed sentence text.
    return [{'text':m.group(),'start':m.start(),'end':m.end()} for m in
        re.finditer(r'[^.!?।\n]+(?:[.!?।]+|$)',draft) if m.group().strip()]

def apply_custom(store,run,progress=None):
    availability=status()
    run['pipeline']='custom'
    if not availability['ready']:
        run['custom']={'status':'not_ready',**availability}
        store.save_run(run);return run
    if not run.get('draft'):return run
    claims=split_claims(run['draft'])
    timing_start=time.perf_counter()
    if progress:progress(2,'Checking claims')
    with MODEL_LOCK:
        for claim in claims:
            claim['passages']=store.retrieve(claim['text'],run['scope'],generation.config()['top_k'])
            claim['evidence']='\n\n'.join(p['text'] for p in claim['passages'])
        store.embedder.unload()
        evidence_seconds=time.perf_counter()-timing_start
        inference_start=time.perf_counter()
        with tempfile.TemporaryDirectory(prefix='claimcheck-progress-') as folder:
            progress_path=Path(folder)/'progress.json';stop=threading.Event()
            def monitor():
                while not stop.wait(.5):
                    try:
                        update=json.loads(progress_path.read_text(encoding='utf-8'))
                        if progress:progress(update['completed'],update['stage'])
                    except (OSError,ValueError):pass
            watcher=threading.Thread(target=monitor,daemon=True);watcher.start()
            try:
                completed=subprocess.run([sys.executable,str(ROOT/'scripts/custom_infer.py')],
                    input=json.dumps({'claims':claims,'progress_path':str(progress_path)}),text=True,encoding='utf-8',capture_output=True,timeout=900,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            finally:stop.set();watcher.join()
    if completed.returncode:
        run['custom']={'status':'error','message':'Custom inference failed; original draft retained.'}
    else:
        result=json.loads(completed.stdout)
        run['custom']={'status':'completed','claims':result,'repair_cycles':1,'experimental':availability.get('experimental',False),'warnings':availability.get('warnings',[]),
            'timings':{'claim_retrieval_seconds':evidence_seconds,'model_inference_seconds':time.perf_counter()-inference_start,'claim_count':len(claims)}}
        with store.db() as db:
            for i,claim in enumerate(result):
                db.execute('INSERT OR REPLACE INTO verdicts VALUES (?,?,?)',(run['id'],i,json.dumps(claim,ensure_ascii=False)))
                db.execute('INSERT OR REPLACE INTO repairs VALUES (?,?,?)',(run['id'],i,json.dumps(claim.get('repair',{}),ensure_ascii=False)))
    store.save_run(run);return run
