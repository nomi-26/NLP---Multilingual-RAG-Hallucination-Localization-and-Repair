"""Page-preserving SQLite storage and NumPy cosine retrieval."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import sqlite3
import threading
import uuid
import numpy as np
import chromadb
from chromadb.config import Settings
from pypdf import PdfReader
from embeddings import Embedder, MODEL_ID, MODEL_REVISION
import generation
from runtime_resources import MODEL_LOCK

ROOT = Path(__file__).resolve().parent

def now():
    return datetime.now(timezone.utc).isoformat()

def language(text):
    kn = sum('\u0c80' <= c <= '\u0cff' for c in text)
    hi = sum('\u0900' <= c <= '\u097f' for c in text)
    latin = sum('a' <= c.lower() <= 'z' for c in text)
    return 'mixed' if kn and latin > kn / 2 else 'kn' if kn else 'hi' if hi else 'en' if latin else 'und'

class RAGStore:
    def __init__(self, data=None, embedder=None):
        self.data = Path(data or ROOT / 'data')
        self.uploads = self.data / 'uploads'
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.database = self.data / 'claimcheck.sqlite3'
        self.embedder = embedder or Embedder()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='document-index')
        self.lock = threading.RLock()
        self.chroma = chromadb.PersistentClient(path=str(self.data / 'chroma'),
            settings=Settings(anonymized_telemetry=False))
        self.collection = self.chroma.get_or_create_collection('claimcheck_bge_m3_v1',
            embedding_function=None, metadata={'hnsw:space':'cosine','model':MODEL_ID,'revision':MODEL_REVISION})
        with self.db() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS indexing_progress (
                  doc_id TEXT PRIMARY KEY, completed INTEGER NOT NULL DEFAULT 0,
                  total INTEGER NOT NULL DEFAULT 0, stage TEXT NOT NULL DEFAULT 'extracting');
                CREATE TABLE IF NOT EXISTS documents (
                  id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL,
                  status TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1,
                  error TEXT, warnings TEXT NOT NULL DEFAULT '[]', language TEXT,
                  page_count INTEGER NOT NULL DEFAULT 0, sha256 TEXT NOT NULL, created TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS pages (
                  doc_id TEXT NOT NULL, number INTEGER NOT NULL, text TEXT NOT NULL,
                  PRIMARY KEY(doc_id, number), FOREIGN KEY(doc_id) REFERENCES documents(id));
                CREATE TABLE IF NOT EXISTS chunks (
                  id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, page INTEGER NOT NULL,
                  start INTEGER NOT NULL, end INTEGER NOT NULL, text TEXT NOT NULL,
                  embedding BLOB NOT NULL, model TEXT NOT NULL, revision TEXT NOT NULL,
                  FOREIGN KEY(doc_id) REFERENCES documents(id));
                CREATE INDEX IF NOT EXISTS chunks_document ON chunks(doc_id);
                CREATE TABLE IF NOT EXISTS runs (
                  id TEXT PRIMARY KEY, created TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS verdicts (
                  run_id TEXT NOT NULL, claim_index INTEGER NOT NULL, payload TEXT NOT NULL,
                  PRIMARY KEY(run_id,claim_index));
                CREATE TABLE IF NOT EXISTS repairs (
                  run_id TEXT NOT NULL, claim_index INTEGER NOT NULL, payload TEXT NOT NULL,
                  PRIMARY KEY(run_id,claim_index));
            ''')
            interrupted=[r[0] for r in db.execute("SELECT id FROM documents WHERE status='processing' AND active=1")]
            for row in db.execute("SELECT id,payload FROM runs WHERE status='generating'").fetchall():
                run = json.loads(row['payload'])
                run.update(status='interrupted', error={'code': 'interrupted', 'message': 'Generation interrupted; evidence remains saved.'})
                db.execute('UPDATE runs SET status=?,payload=? WHERE id=?', ('interrupted', json.dumps(run), row['id']))
        self.rebuild_index()
        for doc_id in interrupted:self.pool.submit(self.index,doc_id)

    def stable_chunk_id(self, doc_id, page, start, end):
        return hashlib.sha256(f'{doc_id}:{page}:{start}:{end}:{MODEL_REVISION}'.encode()).hexdigest()

    def upsert_chunks(self, rows):
        if rows:
            self.collection.upsert(ids=[r['id'] for r in rows],
                embeddings=[np.frombuffer(r['embedding'],dtype=np.float32).tolist() for r in rows],
                documents=[r['text'] for r in rows],
                metadatas=[{'doc_id':r['doc_id'],'page':r['page'],'start':r['start'],'end':r['end'],
                            'model':MODEL_ID,'revision':MODEL_REVISION} for r in rows])

    def rebuild_index(self):
        """Migrate saved NumPy/SQLite vectors and stable IDs; no upload is needed."""
        with self.lock, self.db() as db:
            rows = db.execute('''SELECT c.* FROM chunks c JOIN documents d ON d.id=c.doc_id
                WHERE d.active=1 AND d.status='ready' AND c.model=? AND c.revision=?''',
                (MODEL_ID,MODEL_REVISION)).fetchall()
            wanted=[]
            for raw in rows:
                row=dict(raw); stable=self.stable_chunk_id(row['doc_id'],row['page'],row['start'],row['end'])
                if row['id'] != stable:
                    db.execute('UPDATE chunks SET id=? WHERE id=?',(stable,row['id']))
                    row['id']=stable
                wanted.append(row)
            existing=set(self.collection.get(include=[])['ids'])
            stale=existing-{r['id'] for r in wanted}
            if stale: self.collection.delete(ids=sorted(stale))
            for i in range(0,len(wanted),128): self.upsert_chunks(wanted[i:i+128])
        return {'indexed_chunks':len(wanted),'removed_stale_chunks':len(stale)}

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.database, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA journal_mode=WAL')
        try:
            with db:
                yield db
        finally:
            db.close()

    def warmup(self):
        try:
            self.embedder.load()
        except Exception:
            pass  # Exposed via health; a subsequent upload can retry.

    def documents(self):
        with self.db() as db:
            rows = db.execute('''SELECT d.*, COALESCE(p.completed,0) AS completed_chunks,
                COALESCE(p.total,0) AS total_chunks, COALESCE(p.stage,'extracting') AS indexing_stage
                FROM documents d LEFT JOIN indexing_progress p ON p.doc_id=d.id
                WHERE active=1 ORDER BY created''').fetchall()
        return [dict(dict(r), warnings=json.loads(r['warnings'])) for r in rows]

    def document(self, doc_id, include_removed=False):
        with self.db() as db:
            row = db.execute('SELECT * FROM documents WHERE id=?', (doc_id,)).fetchone()
        if not row or (not include_removed and not row['active']):
            raise KeyError('Document removed or not found')
        return dict(dict(row), warnings=json.loads(row['warnings']))

    def upload(self, name, content):
        name = name.replace('\\', '/').split('/')[-1]
        kind = Path(name).suffix.lower()
        if kind not in ('.pdf', '.txt'):
            raise ValueError('Choose a PDF or TXT file.')
        if not content:
            raise ValueError('The uploaded file is empty.')
        doc_id = uuid.uuid4().hex
        (self.uploads / (doc_id + kind)).write_bytes(content)
        with self.db() as db:
            db.execute('INSERT INTO documents (id,name,kind,status,sha256,created) VALUES (?,?,?,?,?,?)',
                (doc_id, name, kind, 'processing', hashlib.sha256(content).hexdigest(), now()))
        self.pool.submit(self.index, doc_id)
        return self.document(doc_id)

    def index(self, doc_id):
        try:
            doc = self.document(doc_id)
            path = self.uploads / (doc_id + doc['kind'])
            warnings = []
            if doc['kind'] == '.pdf':
                reader = PdfReader(path)
                if reader.is_encrypted:
                    raise ValueError('Password-protected PDF: upload an unlocked copy.')
                if len(reader.pages) > 300:
                    raise ValueError('This CPU baseline supports up to 300 PDF pages per upload.')
                pages = [page.extract_text() or '' for page in reader.pages]
                blank = [i for i, text in enumerate(pages, 1) if not text.strip()]
                if blank:
                    warnings.append(f'Pages without extractable text: {blank}. OCR is unavailable; these pages are not indexed.')
            else:
                data = path.read_bytes()
                try:
                    text = data.decode('utf-16' if data.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig')
                except UnicodeDecodeError:
                    raise ValueError('TXT encoding unsupported. Save as UTF-8 (or UTF-16 with BOM).') from None
                pages = text.split('\f')
            with self.db() as db:
                db.executemany('INSERT OR REPLACE INTO pages VALUES (?,?,?)', [(doc_id, i, text) for i, text in enumerate(pages, 1)])
                db.execute('UPDATE documents SET page_count=?, warnings=?, language=? WHERE id=?',
                    (len(pages), json.dumps(warnings), language('\n'.join(pages)), doc_id))
            if not any(text.strip() for text in pages):
                raise ValueError('Image-only or blank PDF: no extractable text. OCR is unavailable; upload a searchable PDF or TXT.'
                                 if doc['kind'] == '.pdf' else 'This TXT file is empty.')
            if sum(map(len, pages)) > 2_000_000:
                raise ValueError('Extracted text exceeds 2 million characters. Split the document.')
            planned=[(number,self.embedder.chunks(text) if text.strip() else []) for number,text in enumerate(pages,1)]
            total=sum(len(chunks) for _,chunks in planned)
            with self.db() as db:
                existing={r[0] for r in db.execute('SELECT id FROM chunks WHERE doc_id=?',(doc_id,))}
                db.execute('INSERT OR REPLACE INTO indexing_progress VALUES (?,?,?,?)',(doc_id,len(existing),total,'embedding'))
            for number, chunks in planned:
                if not self.document(doc_id, include_removed=True)['active']:
                    return
                chunks=[c for c in chunks if self.stable_chunk_id(doc_id,number,c[0],c[1]) not in existing]
                for first in range(0, len(chunks), 8):
                    batch = chunks[first:first + 8]
                    vectors = self.embedder.encode([c[2] for c in batch])
                    with self.db() as db:
                        if not db.execute('SELECT active FROM documents WHERE id=?', (doc_id,)).fetchone()[0]:
                            return
                        db.executemany('INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?)',
                            [(self.stable_chunk_id(doc_id,number,a,b), doc_id, number, a, b, chunk, vector.tobytes(), MODEL_ID, MODEL_REVISION)
                             for (a, b, chunk), vector in zip(batch, vectors)])
                        db.execute('UPDATE indexing_progress SET completed=(SELECT count(*) FROM chunks WHERE doc_id=?) WHERE doc_id=?',(doc_id,doc_id))
            with self.lock, self.db() as db:
                if db.execute('SELECT active FROM documents WHERE id=?',(doc_id,)).fetchone()[0]:
                    self.upsert_chunks(db.execute('SELECT * FROM chunks WHERE doc_id=?',(doc_id,)).fetchall())
                    db.execute("UPDATE documents SET status='ready' WHERE id=?", (doc_id,))
                    db.execute("UPDATE indexing_progress SET stage='ready',completed=total WHERE doc_id=?",(doc_id,))
        except KeyError:
            return
        except Exception as exc:
            message = str(exc) if isinstance(exc, ValueError) else f'Indexing failed ({type(exc).__name__}). Check model download and memory; remove and upload again.'
            with self.db() as db:
                db.execute("UPDATE documents SET status='error',error=? WHERE id=? AND active=1", (message, doc_id))

    def remove(self, doc_id):
        self.document(doc_id)
        with self.lock, self.db() as db:
            db.execute("UPDATE documents SET active=0,status='removed' WHERE id=?", (doc_id,))
            self.collection.delete(where={'doc_id':doc_id})
        # Retain pages for saved historical runs; retrieval requires active=1.

    def page(self, doc_id, number, historical=False):
        doc = self.document(doc_id, include_removed=historical)
        with self.db() as db:
            row = db.execute('SELECT text FROM pages WHERE doc_id=? AND number=?', (doc_id, number)).fetchone()
        if row is None:
            raise KeyError('Page not found')
        return {'doc_id': doc_id, 'name': doc['name'], 'page': number, 'text': row['text'],
                'kind': doc['kind'], 'page_count': doc['page_count'], 'active': bool(doc['active'])}

    def retrieve(self, question, scope=None, top_k=4):
        if scope and self.document(scope)['status'] != 'ready':
            raise ValueError('The selected document is not ready for retrieval.')
        vector = self.embedder.encode([question])[0]
        with self.lock, self.db() as db:
            docs = db.execute("SELECT id,name FROM documents WHERE active=1 AND status='ready' AND (? IS NULL OR id=?)",(scope,scope)).fetchall()
            names={r['id']:r['name'] for r in docs}
            if not names or not self.collection.count(): return []
            result=self.collection.query(query_embeddings=[vector.tolist()],n_results=min(top_k,self.collection.count()),
                where={'doc_id':{'$in':list(names)}},include=['documents','metadatas','distances'])
            return [{'citation':i+1,'chunk_id':chunk_id,'doc_id':meta['doc_id'],'name':names[meta['doc_id']],
                     'page':meta['page'],'start':meta['start'],'end':meta['end'],'text':text,'score':1-float(distance)}
                    for i,(chunk_id,meta,text,distance) in enumerate(zip(result['ids'][0],result['metadatas'][0],result['documents'][0],result['distances'][0]))]

    def save_run(self, run):
        with self.db() as db:
            db.execute('INSERT OR REPLACE INTO runs VALUES (?,?,?,?)',
                       (run['id'], run['created'], run['status'], json.dumps(run, ensure_ascii=False)))

    def runs(self):
        with self.db() as db:
            return [json.loads(r[0]) for r in db.execute('SELECT payload FROM runs ORDER BY created')]

    def run(self, run_id):
        with self.db() as db:
            row = db.execute('SELECT payload FROM runs WHERE id=?', (run_id,)).fetchone()
        if row is None:
            raise KeyError('Run not found')
        return json.loads(row[0])

    def query(self, question, scope, answer_language, progress=None):
        settings = generation.config()
        question_language = language(question)
        selected = answer_language
        if answer_language == 'auto':
            answer_language = 'kn' if question_language in ('kn', 'mixed') else 'hi' if question_language=='hi' else 'en'
        if settings.get('provider')=='local' and answer_language in ('kn','hi'):
            settings['max_output_tokens']=max(settings['max_output_tokens'],settings.get('multilingual_output_tokens',768))
        if progress:progress(0,'Finding source passages')
        passages = self.retrieve(question, scope, settings['top_k'])
        if progress:progress(1,'Writing the draft')
        run = {'id': uuid.uuid4().hex, 'created': now(), 'question': question,
               'question_language': question_language, 'answer_language': answer_language,
               'requested_answer_language': selected, 'scope': scope, 'passages': passages,
               'settings': {k: settings[k] for k in ('model', 'max_output_tokens', 'top_k')},
               'embedding': {'model': MODEL_ID, 'revision': MODEL_REVISION, 'device': 'cpu',
                             'chunk_tokens': 384, 'overlap_tokens': 64},
               'status': 'generating', 'draft': None, 'verification': 'not_performed'}
        run['settings']['provider']=settings.get('provider','local')
        run['retrieval']={'engine':'chroma','collection':'claimcheck_bge_m3_v1','distance':'cosine','top_k':settings['top_k']}
        run['prompt'] = generation.build_payload(question, answer_language, passages, settings)
        self.save_run(run)
        try:
            if not passages:
                run.update(status='no_evidence', error={'code': 'no_evidence', 'message': 'No indexed text in the selected scope. Upload a document and wait until it is ready.'})
            else:
                with MODEL_LOCK:
                    if hasattr(self.embedder,'unload'): self.embedder.unload()
                    run.update(generation.generate(question, answer_language, passages, settings), status='completed')
        except generation.GenerationError as exc:
            run.update(status=exc.code, error={'code': exc.code, 'message': exc.message, 'details': exc.details})
        except Exception:
            run.update(status='generation_error', error={'code': 'generation_error', 'message': 'Generation failed unexpectedly. Evidence and settings are saved.'})
        self.save_run(run)
        return run
