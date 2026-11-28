"""Contract tests. Embeddings and Gemini HTTP responses are explicit fixtures."""
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import requests
from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas
from PIL import Image
from reportlab.lib.utils import ImageReader
from app import create_app
from rag import RAGStore
import gemini_client

class FixtureEmbedder:
    status, error = 'ready', None
    def load(self): return self
    def chunks(self, text): return [(0, len(text), text)] if text.strip() else []
    def encode(self, texts):
        return np.array([[1., 0., 0.] if 'library' in t.lower() or '\u0c97\u0ccd\u0cb0' in t else [0., 1., 0.] for t in texts], dtype=np.float32)

def pdf_bytes(image_only=False):
    data = io.BytesIO()
    c = canvas.Canvas(data)
    if image_only:
        c.drawImage(ImageReader(Image.new('RGB', (80, 80), 'white')), 50, 600, width=80, height=80)
    else:
        c.drawString(50, 750, 'Library opens at 9 AM.')
        c.showPage()
        c.drawString(50, 750, 'Library closes at 6 PM. Bring a university ID.')
    c.save()
    return data.getvalue()

def response(status, obj):
    r = requests.Response(); r.status_code = status
    r._content = json.dumps(obj).encode('utf-8')
    return r

class RAGTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.store = RAGStore(self.temp.name, FixtureEmbedder())
        self.client = TestClient(create_app(self.store, warmup=False))
        self.client.__enter__()
        self.settings = {'key':'test-key-never-real', 'model':'gemini-2.5-flash-lite',
                         'free_confirmed':True, 'max_output_tokens':1024, 'top_k':4, 'provider':'gemini'}

    def tearDown(self):
        self.store.pool.shutdown(wait=True)
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def upload(self, name, data):
        r = self.client.post('/api/documents', files={'file':(name, data)})
        self.assertEqual(r.status_code, 202)
        doc = r.json()
        for _ in range(100):
            current = self.store.document(doc['id'])
            if current['status'] != 'processing': return current
            time.sleep(.02)
        self.fail('indexing timeout')

    def test_page_offsets_scope_removal_and_historical_citations(self):
        doc = self.upload('english.pdf', pdf_bytes())
        other = self.upload('other.txt', b'Swimming pool opens at noon.')
        self.assertEqual(doc['status'], 'ready')
        hits = self.client.post('/api/retrieve', json={'question':'library hours', 'scope':doc['id']}).json()['passages']
        self.assertEqual({p['doc_id'] for p in hits}, {doc['id']})
        self.assertEqual({p['page'] for p in hits}, {1, 2})
        for hit in hits:
            page = self.store.page(doc['id'], hit['page'])
            self.assertEqual(page['text'][hit['start']:hit['end']], hit['text'])
        with patch('generation.config', return_value={**self.settings, 'key':''}):
            saved = self.client.post('/api/query', json={'question':'library hours','scope':doc['id'],'answer_language':'kn'}).json()
        self.assertEqual(saved['status'], 'key_missing')
        self.client.delete('/api/documents/' + doc['id'])
        hits = self.client.post('/api/retrieve', json={'question':'library hours'}).json()['passages']
        self.assertEqual({p['doc_id'] for p in hits}, {other['id']})
        self.assertEqual(self.client.post('/api/retrieve', json={'question':'library hours','scope':doc['id']}).status_code, 400)
        historical = self.client.get(f'/api/runs/{saved["id"]}/citations/2').json()
        self.assertFalse(historical['active'])
        self.assertEqual(historical['text'][historical['start']:historical['end']], historical['excerpt'])

    def test_image_only_and_bad_upload(self):
        doc = self.upload('scan.pdf', pdf_bytes(True))
        self.assertEqual(doc['status'], 'error')
        self.assertIn('OCR is unavailable', doc['error'])
        self.assertEqual(self.client.post('/api/documents', files={'file':('bad.exe',b'x')}).status_code,400)
        self.assertEqual(self.client.get('/.env').status_code, 404)
        self.assertEqual(self.client.post('/api/query', json={'question':'hello'}, headers={'Origin':'https://unrelated.example'}).status_code,403)

    def test_four_language_combinations_and_quota_retention(self):
        doc = self.upload('english.txt', b'Library closes at 6 PM. Bring an ID.')
        questions = {'en':'When does the library close?', 'kn':'ಗ್ರಂಥಾಲಯ ಯಾವಾಗ ಮುಚ್ಚುತ್ತದೆ?'}
        drafts = {'en':'The library closes at 6 PM. [1]', 'kn':'ಗ್ರಂಥಾಲಯ ಸಂಜೆ 6 ಗಂಟೆಗೆ ಮುಚ್ಚುತ್ತದೆ. [1]'}
        completed = []
        for question_language, question in questions.items():
            for answer_language in ('en','kn'):
                with patch('generation.config',return_value=self.settings), patch('gemini_client.requests.request',return_value=response(200,{
                    'candidates':[{'content':{'parts':[{'text':drafts[answer_language]}]},'finishReason':'STOP'}],
                    'usageMetadata':{'totalTokenCount':30}})) as http:
                    run = self.client.post('/api/query',json={'question':question,'scope':doc['id'],'answer_language':answer_language}).json()
                    self.assertEqual(run['status'],'completed')
                    self.assertEqual(run['question_language'],question_language)
                    self.assertEqual(run['answer_language'],answer_language)
                    payload = http.call_args.kwargs['json']
                    self.assertIn('Kannada' if answer_language=='kn' else 'English', payload['systemInstruction']['parts'][0]['text'])
                    self.assertEqual(run['draft'],drafts[answer_language])
                    self.assertNotIn(self.settings['key'],json.dumps(run))
                    completed.append(run)
        with patch('generation.config',return_value=self.settings), patch('gemini_client.requests.request',return_value=response(429,{'error':{'details':[]}})) as http:
            run = self.client.post('/api/query',json={'question':'library hours','scope':doc['id']}).json()
            self.assertEqual(run['status'],'quota_exhausted')
            self.assertEqual(http.call_count,1)
        for run in completed:
            self.assertEqual(self.client.get('/api/runs/'+run['id']).json()['draft'],run['draft'])

    def test_free_tier_guard_never_calls_provider(self):
        with patch('gemini_client.requests.request') as http:
            with self.assertRaises(gemini_client.GenerationError):
                gemini_client.generate('hello','en',[],{**self.settings,'free_confirmed':False})
            with self.assertRaises(gemini_client.GenerationError):
                gemini_client.generate('hello','en',[],{**self.settings,'model':'paid-model'})
            http.assert_not_called()

    def test_kannada_budget_and_retry_finish_reason(self):
        import generation
        doc=self.upload('budget.txt',b'Library closes at 6 PM.')
        settings={**self.settings,'provider':'local','max_output_tokens':192,'multilingual_output_tokens':768}
        with patch('generation.config',return_value=settings),patch('generation.generate',return_value={'draft':'fixture','finish_reason':'STOP'}) as generated:
            run=self.store.query('Closing time?',doc['id'],'kn')
            self.assertEqual(generated.call_args.args[-1]['max_output_tokens'],768)
            self.assertEqual(run['settings']['max_output_tokens'],768)
        responses=[{'draft':'English output','seconds':1,'finish_reason':'MAX_TOKENS'},
                   {'draft':'\u0c95\u0ca8\u0ccd\u0ca8\u0ca1','seconds':1,'finish_reason':'STOP'}]
        with patch('quantized_generation.generate',side_effect=responses):
            result=generation.generate('Question','kn',[],{'provider':'local','engine':'llama_cpp','max_output_tokens':768})
        self.assertEqual(result['finish_reason'],'STOP')
        self.assertEqual(result['original_draft'],'English output')

    def test_real_stage_progress_contract(self):
        session='stage-test';headers={'X-Chat-Session':session}
        self.client.post('/api/chat-session/'+session+'/touch')
        def draft(question,scope,answer_language,progress):
            progress(0,'Finding source passages');progress(1,'Writing the draft')
            self.assertEqual(self.client.get('/api/chat-progress',headers=headers).json()['completed'],1)
            return {'id':'progress-run','created':'2026-11-28','status':'completed','draft':'Fixture','passages':[]}
        def custom(store,run,progress):
            for value,stage in [(2,'Checking claims'),(3,'Locating error spans'),(4,'Repairing and rechecking')]:
                progress(value,stage)
                self.assertEqual(self.client.get('/api/chat-progress',headers=headers).json()['completed'],value)
            return dict(run,custom={'status':'completed'})
        with patch('custom_engine.status',return_value={'ready':True}),patch.object(self.store,'query',side_effect=draft),patch('custom_engine.apply_custom',side_effect=custom):
            self.assertEqual(self.client.post('/api/custom/query',headers=headers,json={'question':'Test'}).status_code,200)
        self.assertEqual(self.client.get('/api/chat-progress',headers=headers).json()['completed'],5)
        self.client.post('/api/chat-session/'+session+'/end')
        self.assertEqual(self.client.get('/api/chat-progress',headers=headers).json()['completed'],0)

    def test_session_end_removes_only_its_chat(self):
        for session in ('one','two'):
            self.client.post('/api/chat-session/'+session+'/touch')
            self.store.save_run({'id':session,'created':'2026-11-27','status':'completed','chat_session':session,'draft':'test'})
        self.assertEqual(self.client.post('/api/chat-session/one/end').status_code,200)
        self.assertEqual([r['id'] for r in self.store.runs()],['two'])
        self.client.post('/api/chat-session/two/end')
        self.assertEqual(self.store.runs(),[])

    def test_progress_resume_and_custom_gate(self):
        doc=self.upload('resume.txt',b'Library closes at 6 PM.')
        progress=next(d for d in self.store.documents() if d['id']==doc['id'])
        self.assertEqual((progress['completed_chunks'],progress['total_chunks']),(1,1))
        with self.store.db() as db:
            db.execute("UPDATE documents SET status='processing' WHERE id=?",(doc['id'],))
        embedder=FixtureEmbedder()
        with patch.object(embedder,'encode',side_effect=AssertionError('Resume must reuse completed vectors')):
            reopened=RAGStore(self.temp.name,embedder)
            reopened.pool.shutdown(wait=True)
        self.assertEqual(reopened.document(doc['id'])['status'],'ready')
        self.assertEqual(len(reopened.collection.get(where={'doc_id':doc['id']})['ids']),1)
        with patch('custom_engine.status',return_value={'ready':False,'problems':['review required']}),patch.object(self.store,'query') as generate:
            result=self.client.post('/api/custom/query',json={'question':'When?','answer_language':'en'})
            self.assertEqual(result.status_code,503)
            generate.assert_not_called()

    def test_numpy_migration_chroma_reopen_and_claim_retrieval(self):
        doc=self.upload('legacy.txt',b'Library closes at 6 PM.')
        with self.store.db() as db:
            row=db.execute('SELECT * FROM chunks WHERE doc_id=?',(doc['id'],)).fetchone()
            stable=row['id']
            db.execute('UPDATE chunks SET id=? WHERE id=?',('old-numpy-id',stable))
        self.store.collection.delete(ids=[stable])
        with patch.object(self.store.embedder,'encode',side_effect=AssertionError('Migration must reuse saved vectors')):
            result=self.store.rebuild_index()
        self.assertEqual(result['indexed_chunks'],1)
        self.assertEqual(self.store.collection.get(ids=[stable])['ids'],[stable])
        reopened=RAGStore(self.temp.name,FixtureEmbedder())
        try:
            hits=reopened.retrieve('Library closes at 6 PM.',doc['id'])
            self.assertEqual(hits[0]['chunk_id'],stable)
            self.assertEqual(hits[0]['page'],1)
            reopened.remove(doc['id'])
            self.assertEqual(reopened.collection.get(where={'doc_id':doc['id']})['ids'],[])
        finally:reopened.pool.shutdown(wait=True)

if __name__ == '__main__': unittest.main(verbosity=2)
