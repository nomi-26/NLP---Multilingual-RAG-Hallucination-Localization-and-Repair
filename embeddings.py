"""Pinned BGE-M3 dense embeddings, exclusively on the laptop CPU."""
from pathlib import Path
import os
import threading
from runtime_resources import MODEL_LOCK

ROOT = Path(__file__).resolve().parent
MODEL_ID = 'BAAI/bge-m3'
MODEL_REVISION = '5617a9f61b028005a4858fdac845db406aefb181'
MODEL_PATH = ROOT / 'data/models/bge-m3'
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')


def download_model():
    from huggingface_hub import snapshot_download
    MODEL_PATH.mkdir(parents=True, exist_ok=True)
    snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=str(MODEL_PATH),
        allow_patterns=['*.json', '1_Pooling/config.json', 'pytorch_model.bin',
                        'sentencepiece.bpe.model'], max_workers=2)
    return MODEL_PATH


class InProcessEmbedder:
    def __init__(self):
        self.model = None
        self.lock = threading.RLock()
        self.status = 'not_loaded'
        self.error = None

    def load(self):
        with MODEL_LOCK, self.lock:
            if self.model is not None:
                return self.model
            try:
                self.status = 'loading'
                # Once complete, stay offline; no network checks on each restart.
                if not (MODEL_PATH / 'download-complete.txt').exists():
                    self.status = 'downloading'
                    download_model()
                    (MODEL_PATH / 'download-complete.txt').write_text(MODEL_REVISION)
                import torch
                from sentence_transformers import SentenceTransformer
                torch.set_num_threads(2)
                self.model = SentenceTransformer(str(MODEL_PATH), device='cpu',
                    local_files_only=True, trust_remote_code=False,
                    model_kwargs={'dtype': torch.float16})
                self.model.max_seq_length = 512
                self.status, self.error = 'ready', None
                return self.model
            except Exception as exc:
                self.status, self.error = 'error', type(exc).__name__
                raise

    def encode(self, texts):
        with MODEL_LOCK, self.lock:
            return self.load().encode(texts, batch_size=2, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False).astype('float32')

    def chunks(self, text):
        """Use tokenizer offsets so chunks never cross a page or lose original text."""
        with MODEL_LOCK, self.lock:
            tokenizer = self.load().tokenizer
            tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                               truncation=False)['offset_mapping']
        result = []
        for first in range(0, len(tokens), 320):
            window = tokens[first:first + 384]
            if not window:
                break
            start, end = window[0][0], window[-1][1]
            if text[start:end].strip():
                result.append((start, end, text[start:end]))
            if first + 384 >= len(tokens):
                break
        return result

    def unload(self):
        import gc
        with MODEL_LOCK, self.lock:
            self.model = None
            gc.collect()
            self.status = 'not_loaded'


class Embedder:
    """Isolate Torch allocations so unloading really returns memory to Windows."""
    def __init__(self):
        self.lock=threading.RLock();self.status='not_loaded';self.error=None
        self.process=None;self.log=None

    def _request(self,operation,**values):
        import json,queue
        self.process.stdin.write(json.dumps({'operation':operation,**values},ensure_ascii=False)+'\n')
        self.process.stdin.flush()
        try:line=self.responses.get(timeout=300)
        except queue.Empty:
            self.unload();self.status='error';self.error='Embedding worker timeout'
            raise TimeoutError(self.error)
        if not line:raise RuntimeError('Embedding worker exited; inspect logs/embedding-worker.log')
        result=json.loads(line)
        if 'error' in result:raise RuntimeError(result['error'])
        return result['result']

    def load(self):
        import subprocess,sys,queue
        with MODEL_LOCK,self.lock:
            if self.process is not None and self.process.poll() is None:return self
            self.status='loading'
            (ROOT/'logs').mkdir(exist_ok=True)
            self.log=(ROOT/'logs/embedding-worker.log').open('a',encoding='utf-8')
            self.process=subprocess.Popen([sys.executable,str(ROOT/'scripts/embedding_worker.py')],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,encoding='utf-8',bufsize=1,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            self.responses=queue.Queue()
            process=self.process;responses=self.responses
            def read_output():
                for line in process.stdout:responses.put(line)
                responses.put('')
            threading.Thread(target=read_output,daemon=True).start()
            try:self._request('load')
            except Exception as exc:
                self.unload();self.status='error';self.error=type(exc).__name__;raise
            self.status='ready';self.error=None
            return self

    def chunks(self,text):
        with MODEL_LOCK,self.lock:
            self.load();return [tuple(c) for c in self._request('chunks',text=text)]

    def encode(self,texts):
        import numpy as np
        with MODEL_LOCK,self.lock:
            self.load();return np.asarray(self._request('encode',texts=list(texts)),dtype=np.float32)

    def unload(self):
        import subprocess
        with MODEL_LOCK,self.lock:
            if self.process:
                self.process.terminate()
                try:self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
                self.process.stdin.close();self.process.stdout.close();self.process=None
            if self.log:self.log.close();self.log=None
            self.status='not_loaded'
