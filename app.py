"""ClaimCheck local traditional RAG service."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import platform
import threading
import time
from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from rag import RAGStore
import gemini_client
import generation
import custom_engine

ROOT = Path(__file__).resolve().parent

class Query(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    scope: str | None = None
    answer_language: Literal['auto', 'en', 'kn', 'hi'] = 'auto'

def create_app(store=None, warmup=True):
    sessions={}
    progress_states={}
    session_lock=threading.RLock()
    def delete_history(session=None):
        with app.state.store.db() as db:
            ids=[r['id'] for r in app.state.store.runs() if session is None or r.get('chat_session')==session]
            for run_id in ids:
                for table in ('verdicts','repairs','runs'):
                    db.execute('DELETE FROM '+table+' WHERE '+('id' if table=='runs' else 'run_id')+'=?',(run_id,))
    def bind_session(run,request):
        session=request.headers.get('x-chat-session')
        if session:
            with session_lock:
                run['chat_session']=session
                app.state.store.save_run(run)
                if session not in sessions:delete_history(session)
        return run
    @asynccontextmanager
    async def lifespan(app):
        app.state.store = store or RAGStore()
        if store is None:delete_history()
        stopped=threading.Event()
        def expire_sessions():
            while not stopped.wait(30):
                with session_lock:
                    for session,last_seen in list(sessions.items()):
                        if time.monotonic()-last_seen>120:
                            sessions.pop(session,None);progress_states.pop(session,None);delete_history(session)
        threading.Thread(target=expire_sessions,daemon=True).start()
        if warmup:
            threading.Thread(target=app.state.store.warmup, daemon=True).start()
        yield
        stopped.set()
        app.state.store.pool.shutdown(wait=False, cancel_futures=True)
        if hasattr(app.state.store.embedder,'unload'):app.state.store.embedder.unload()

    app = FastAPI(title='ClaimCheck', lifespan=lifespan)

    @app.get('/api/chat-progress')
    def chat_progress(request:Request):
        return progress_states.get(request.headers.get('x-chat-session'),{'completed':0,'total':5,'stage':'Waiting'})

    @app.post('/api/chat-session/{session}/touch')
    def touch_session(session:str):
        with session_lock:sessions[session]=time.monotonic()
        return {'active':True}

    @app.post('/api/chat-session/{session}/end')
    def end_session(session:str):
        with session_lock:
            sessions.pop(session,None);progress_states.pop(session,None);delete_history(session)
        return {'deleted':True}

    @app.middleware('http')
    async def local_origins(request: Request, call_next):
        origin = request.headers.get('origin')
        if origin and origin not in {'http://127.0.0.1:8000', 'http://localhost:8000', 'http://testserver'}:
            return JSONResponse({'detail': 'Cross-origin access is disabled.'}, status_code=403)
        return await call_next(request)

    @app.get('/', include_in_schema=False)
    @app.get('/ClaimCheck.html', include_in_schema=False)
    def dashboard():
        return FileResponse(ROOT / 'ClaimCheck.html', media_type='text/html')

    app.mount('/static', StaticFiles(directory=ROOT / 'static'), name='static')

    @app.get('/api/health')
    def health():
        store = app.state.store
        with store.db() as db:
            db.execute('SELECT 1')
        settings = generation.config()
        return {'status': 'ok', 'python': platform.python_version(), 'device': 'cpu',
                'embedding_status': store.embedder.status, 'embedding_error': store.embedder.error,
                'generation_provider':settings['provider'],'generation_model':settings['model'],
                'chroma_chunks':store.collection.count(),
                'custom_verifier_trained': custom_engine.status()['ready'], 'ocr_available': False}

    @app.get('/api/documents')
    def documents():
        return app.state.store.documents()

    @app.post('/api/documents', status_code=202)
    async def upload(file: UploadFile = File(...)):
        content = await file.read(25 * 1024 * 1024 + 1)
        await file.close()
        if len(content) > 25 * 1024 * 1024:
            raise HTTPException(413, 'Upload limit is 25 MB per file.')
        try:
            return await run_in_threadpool(app.state.store.upload, file.filename or 'upload', content)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.delete('/api/documents/{doc_id}')
    def remove(doc_id: str):
        try:
            app.state.store.remove(doc_id)
            return {'removed': doc_id}
        except KeyError:
            raise HTTPException(404, 'Document not found') from None

    @app.get('/api/documents/{doc_id}/pages/{page}')
    def page(doc_id: str, page: int):
        try:
            return app.state.store.page(doc_id, page)
        except KeyError:
            raise HTTPException(404, 'Document or page removed/not found') from None

    @app.get('/api/documents/{doc_id}/file')
    def document_file(doc_id: str):
        try:
            doc = app.state.store.document(doc_id, include_removed=True)
            return FileResponse(app.state.store.uploads / (doc_id + doc['kind']),
                media_type='application/pdf' if doc['kind'] == '.pdf' else 'text/plain',
                filename=doc['name'], content_disposition_type='inline')
        except KeyError:
            raise HTTPException(404, 'Document not found') from None

    @app.get('/api/runs')
    def runs():
        return app.state.store.runs()

    @app.get('/api/runs/{run_id}')
    def run(run_id: str):
        try:
            return app.state.store.run(run_id)
        except KeyError:
            raise HTTPException(404, 'Run not found') from None

    @app.get('/api/runs/{run_id}/citations/{citation}')
    def citation(run_id: str, citation: int):
        try:
            saved = app.state.store.run(run_id)
            if not 1 <= citation <= len(saved['passages']):
                raise KeyError()
            passage = saved['passages'][citation - 1]
            page = app.state.store.page(passage['doc_id'], passage['page'], historical=True)
            return dict(page, excerpt=passage['text'], start=passage['start'], end=passage['end'])
        except KeyError:
            raise HTTPException(404, 'Citation not found') from None

    @app.post('/api/retrieve')
    def retrieve(query: Query):
        if not query.question.strip():
            raise HTTPException(422, 'Question must not be blank')
        try:
            return {'passages': app.state.store.retrieve(query.question, query.scope, generation.config()['top_k'])}
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, str(exc)) from None
        except Exception:
            raise HTTPException(503, 'Embedding model unavailable. Check /api/health and model download.') from None

    @app.post('/api/query')
    def query(query: Query, request:Request):
        if not query.question.strip():
            raise HTTPException(422, 'Question must not be blank')
        try:
            return bind_session(app.state.store.query(query.question, query.scope, query.answer_language),request)
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, str(exc)) from None
        except Exception:
            raise HTTPException(503, 'Embedding model unavailable. Check /api/health and model download.') from None

    @app.get('/api/gemini/status')
    def gemini_status():
        return gemini_client.check_account()

    @app.get('/api/custom/status')
    def custom_status():return {**custom_engine.status(),'verifier_review':custom_engine.verifier_review_status()}

    @app.post('/api/custom/query')
    def custom_query(query: Query, request:Request):
        if not query.question.strip():raise HTTPException(422,'Question must not be blank')
        available=custom_engine.status()
        review_available=custom_engine.verifier_review_status()
        if not available['ready'] and not review_available['ready']:
            raise HTTPException(503,'Custom verification is not ready: '+ '; '.join(available['problems'])+'. No unverified answer was generated.')
        try:
            session=request.headers.get('x-chat-session')
            def progress(completed,stage):
                if session in sessions:progress_states[session]={'completed':completed,'total':5,'stage':stage}
            run=bind_session(app.state.store.query(query.question,query.scope,query.answer_language,progress=progress),request)
            result=bind_session((custom_engine.apply_custom if available['ready'] else custom_engine.apply_verifier_review)(app.state.store,run,progress=progress),request)
            if result.get('custom',{}).get('status')=='completed' or result.get('review',{}).get('status')=='completed':progress(5,'Finished')
            else:progress(progress_states.get(session,{}).get('completed',0),'Stopped: answer or verification did not complete')
            return result
        except (KeyError,ValueError) as exc:
            raise HTTPException(400,str(exc)) from None

    @app.post('/api/gemini/probe')
    def gemini_probe():
        return gemini_client.check_account(probe=True)

    return app

app = create_app()

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8000)
