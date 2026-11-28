"""Private newline-JSON embedding worker; stdout is protocol only."""
from pathlib import Path
import contextlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from embeddings import InProcessEmbedder
sys.stdin.reconfigure(encoding='utf-8');sys.stdout.reconfigure(encoding='utf-8')
embedder=InProcessEmbedder()
for line in sys.stdin:
    try:
        request=json.loads(line)
        with contextlib.redirect_stdout(sys.stderr):
            if request['operation']=='load':embedder.load();result=True
            elif request['operation']=='chunks':result=embedder.chunks(request['text'])
            elif request['operation']=='encode':result=embedder.encode(request['texts']).tolist()
            else:raise ValueError('Unknown operation')
        response={'result':result}
    except Exception as exc:response={'error':type(exc).__name__+': '+str(exc)}
    print(json.dumps(response,ensure_ascii=False),flush=True)
