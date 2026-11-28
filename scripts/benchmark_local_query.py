"""Real retrieval and local draft timing on the uploaded synthetic test corpus."""
from pathlib import Path
import json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from rag import RAGStore
store=RAGStore()
try:
    doc=next(d for d in store.documents() if d['name']=='Synthetic_RAG_Hallucination_Test_Corpus.pdf' and d['status']=='ready')
    start=time.perf_counter()
    run=store.query('How many paired hourly observations were retained: 1,248 or 1,284?',doc['id'],'en')
    report={'live_models':True,'scope':doc['id'],'wall_seconds':time.perf_counter()-start,
            'retrieved_chunks':len(run['passages']),'status':run['status'],'draft':run.get('draft'),
            'generator_seconds':run.get('seconds'),'model_startup_seconds':run.get('model_startup_seconds'),
            'generation_request_seconds':run.get('generation_request_seconds'),'usage':run.get('usage'),
            'limitation':'One draft-only run. No custom inference included; not a controlled before/after speed benchmark.'}
    (ROOT/'data/reports/query_latency_v2.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
finally:store.pool.shutdown(wait=True)
