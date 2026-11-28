"""Recheck language fixes with real local inference and persisted Chroma data."""
from pathlib import Path
import json
import time
import requests
ROOT=Path(__file__).resolve().parents[1]
BASE='http://127.0.0.1:8000'

def main():
    deadline=time.monotonic()+90
    while time.monotonic()<deadline:
        try:
            if requests.get(BASE+'/api/health',timeout=3).ok:break
        except requests.RequestException:pass
        time.sleep(1)
    else:raise RuntimeError('App startup did not finish')
    prior=json.loads((ROOT/'data/reports/live_rag_tests.json').read_text(encoding='utf-8'))
    doc_id=prior['english_document_id']
    runs=requests.get(BASE+'/api/runs',timeout=20).json()
    first=next(r for r in runs if r['id']==prior['language_runs'][0]['run_id'])
    expected={p['chunk_id'] for p in first['passages']}
    result=requests.post(BASE+'/api/retrieve',json={'question':'When does the library close?','scope':doc_id},timeout=240).json()
    assert {p['chunk_id'] for p in result['passages']}==expected
    print('PASS actual app restart: stable Chroma IDs and scoped retrieval survive',flush=True)
    report={'retrieval_after_restart':'passed','uses_fixtures':False,'model':'Qwen3-4B Q4_K_M','runs':[]}
    questions={'en':'What time does the library close?','kn':'ಗ್ರಂಥಾಲಯ ಯಾವ ಸಮಯಕ್ಕೆ ಮುಚ್ಚುತ್ತದೆ?'}
    try:
        for qlang,question in questions.items():
            for alang in ('en','kn'):
                run=requests.post(BASE+'/api/query',json={'question':question,'scope':doc_id,'answer_language':alang},timeout=900).json()
                draft=run.get('draft') or ''
                language_ok=any('\u0c80'<=c<='\u0cff' for c in draft) if alang=='kn' else not any('\u0c80'<=c<='\u0cff' for c in draft)
                entry={'question_language':qlang,'answer_language':alang,'run_id':run['id'],'status':run['status'],
                       'draft':draft,'script_check':language_ok,'seconds':run.get('seconds'),'attempts':run.get('generation_attempts',[])}
                report['runs'].append(entry)
                print(qlang+'->'+alang,run['status'],'language',language_ok,flush=True)
        run=requests.post(BASE+'/api/query',json={'question':'पुस्तकालय कब बंद होता है?','scope':doc_id,'answer_language':'hi'},timeout=900).json()
        report['hindi_smoke']={'status':run['status'],'run_id':run['id'],'draft':run.get('draft'),
            'script_check':any('\u0900'<=c<='\u097f' for c in (run.get('draft') or ''))}
        print('Hindi local generation',report['hindi_smoke']['status'],report['hindi_smoke']['script_check'],flush=True)
    finally:
        (ROOT/'data/reports/live_language_retest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
