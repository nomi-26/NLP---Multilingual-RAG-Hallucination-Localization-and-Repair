"""Actual HTTP uploads + BGE/Chroma retrieval + local generation (no model fixtures)."""
from pathlib import Path
import json
import sys
import time
import requests
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
BASE='http://127.0.0.1:8000'
folder=ROOT/'data/test-documents';folder.mkdir(parents=True,exist_ok=True)
report={'test_type':'real HTTP uploads, real BGE-M3/Chroma, real local Qwen generation; authored test documents', 'checks':[],'language_runs':[]}

def check(name,condition):
    report['checks'].append({'name':name,'passed':bool(condition)})
    print(name,'PASS' if condition else 'FAIL',flush=True)
    assert condition,name

def upload(path):
    with path.open('rb') as f:
        r=requests.post(BASE+'/api/documents',files={'file':(path.name,f)},timeout=30)
    r.raise_for_status();doc=r.json();deadline=time.monotonic()+600
    while time.monotonic()<deadline:
        docs=requests.get(BASE+'/api/documents',timeout=15).json()
        latest=next(d for d in docs if d['id']==doc['id'])
        if latest['status']!='processing':return latest
        time.sleep(2)
    raise TimeoutError('CPU indexing timeout')

def main():
    pdf=folder/'English Library Policy.pdf'
    c=canvas.Canvas(str(pdf));c.drawString(50,750,'Library membership policy. University students may borrow two books.')
    c.showPage();c.drawString(50,750,'The library opens at 9 AM and closes at 6 PM, Monday through Friday.')
    c.drawString(50,730,'Students must bring a university ID.');c.save()
    text=folder/'Kannada Library Policy.txt'
    text.write_text('ಗ್ರಂಥಾಲಯವು ಬೆಳಿಗ್ಗೆ 9 ಗಂಟೆಗೆ ತೆರೆದು ಸಂಜೆ 6 ಗಂಟೆಗೆ ಮುಚ್ಚುತ್ತದೆ. ವಿದ್ಯಾರ್ಥಿಗಳು ವಿಶ್ವವಿದ್ಯಾಲಯದ ಗುರುತಿನ ಚೀಟಿ ತರಬೇಕು.',encoding='utf-8')
    scan=folder/'Image Only.pdf';c=canvas.Canvas(str(scan));c.drawImage(ImageReader(Image.new('RGB',(100,100),'white')),50,650,100,100);c.save()
    english=upload(pdf);kannada=upload(text);image=upload(scan)
    report['documents']={'english':english,'kannada':kannada,'image_only':image}
    check('PDF indexed with two pages',english['status']=='ready' and english['page_count']==2)
    check('Kannada TXT indexed',kannada['status']=='ready')
    check('Image-only PDF clearly reports no OCR',image['status']=='error' and 'OCR is unavailable' in image['error'])
    questions={'en':'What time does the library close?','kn':'ಗ್ರಂಥಾಲಯ ಯಾವ ಸಮಯಕ್ಕೆ ಮುಚ್ಚುತ್ತದೆ?'}
    for qlang,question in questions.items():
        hits=requests.post(BASE+'/api/retrieve',json={'question':question,'scope':english['id']},timeout=180).json()['passages']
        check(qlang+' scoped retrieval',bool(hits) and all(p['doc_id']==english['id'] for p in hits))
        check(qlang+' retrieves actual hours page',hits[0]['page']==2 and '6 PM' in hits[0]['text'])
        for alang in ('en','kn'):
            tick=time.perf_counter()
            r=requests.post(BASE+'/api/query',json={'question':question,'scope':english['id'],'answer_language':alang},timeout=700)
            r.raise_for_status();run=r.json()
            passed=run['status']=='completed' and bool(run['draft'])
            language_ok=any('\u0c80'<=c<='\u0cff' for c in (run['draft'] or '')) if alang=='kn' else not any('\u0c80'<=c<='\u0cff' for c in (run['draft'] or ''))
            report['language_runs'].append({'question_language':qlang,'answer_language':alang,'run_id':run['id'],
                'status':run['status'],'draft':run['draft'],'seconds':time.perf_counter()-tick,
                'language_script_check':language_ok,'live_generation_passed':passed})
            print(qlang+'->'+alang,run['status'],'script check',language_ok,flush=True)
            if not passed:continue
            for p in run['passages']:
                page=requests.get(BASE+f'/api/runs/{run["id"]}/citations/{p["citation"]}',timeout=30).json()
                check('citation '+run['id'][:6]+'/'+str(p['citation']),page['text'][page['start']:page['end']]==p['text'] and page['page']==p['page'])
    before=requests.get(BASE+'/api/runs',timeout=30).json()
    requests.delete(BASE+'/api/documents/'+kannada['id'],timeout=30).raise_for_status()
    hits=requests.post(BASE+'/api/retrieve',json={'question':questions['kn']},timeout=180).json()['passages']
    check('Removed TXT excluded from all-document retrieval',all(p['doc_id']!=kannada['id'] for p in hits))
    check('Completed runs retained after removal',len(requests.get(BASE+'/api/runs',timeout=30).json())>=len(before))
    report['english_document_id']=english['id']

if __name__=='__main__':
    try:main()
    finally:
        target=ROOT/'data/reports/live_rag_tests.json';target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print('Report saved',target,flush=True)
