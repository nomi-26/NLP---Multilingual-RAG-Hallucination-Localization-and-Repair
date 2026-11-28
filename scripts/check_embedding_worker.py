"""Real BGE worker lifecycle and vectors; no model fixtures."""
from pathlib import Path
import json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from embeddings import Embedder
parent=psutil.Process();before=parent.memory_info().rss;start=time.perf_counter()
embedder=Embedder()
try:
    vectors=embedder.encode(['The library closes at 6 PM.','The library opens at 9 AM.'])
    assert vectors.shape==(2,1024) and np.isfinite(vectors).all()
    # BGE normalizes in float16; use its precision, not a float32 tolerance.
    assert np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-3)
    source='The library closes at 6 PM.'
    for a,b,text in embedder.chunks(source):assert source[a:b]==text
    pid=embedder.process.pid
finally:embedder.unload()
assert not psutil.pid_exists(pid)
report={'real_BGE':True,'dimensions':list(vectors.shape),'worker_exited':True,
        'parent_rss_before':before,'parent_rss_after':parent.memory_info().rss,'norms':np.linalg.norm(vectors,axis=1).tolist(),'seconds':time.perf_counter()-start}
(ROOT/'data/reports/embedding_worker_check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
