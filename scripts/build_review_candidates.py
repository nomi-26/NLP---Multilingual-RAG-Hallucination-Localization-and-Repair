"""100 source-grouped candidates; NEVER mark machine labels as human reviewed."""
from pathlib import Path
import csv
import hashlib
import html
import json
import re

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/review'

# Short translations are machine-authored candidates, not independent validation.
# sid, correct English, Kannada, token to replace EN/KN, bad token EN/KN, category
FACTS=[
 ('14292','The Hayward Butcher Shop phone number is (510) 889-8690.','ಹೇವರ್ಡ್ ಬಚ್ಚರ್ ಶಾಪ್ ದೂರವಾಣಿ ಸಂಖ್ಯೆ (510) 889-8690.', '(510) 889-8690','(510) 889-8690','(510) 889-0000','(510) 889-0000','wrong_number'),
 ('12251','Eurozone crisis was a widely used term in 2011.','ಯೂರೋಜೋನ್ ಬಿಕ್ಕಟ್ಟು 2011ರಲ್ಲಿ ವ್ಯಾಪಕವಾಗಿ ಬಳಸಲಾದ ಪದವಾಗಿತ್ತು.','2011','2011','2001','2001','wrong_date'),
 ('15114','Knights Inn Kissimmee is listed among cheap Florida hotels.','ನೈಟ್ಸ್ ಇನ್ ಕಿಸಿಮ್ಮಿ ಅಗ್ಗದ ಫ್ಲೋರಿಡಾ ಹೋಟೆಲ್‌ಗಳ ಪಟ್ಟಿಯಲ್ಲಿದೆ.','Florida','ಫ್ಲೋರಿಡಾ','Alaska','ಅಲಾಸ್ಕಾ','wrong_name'),
 ('12277','Click Finish to restart the computer.','ಕಂಪ್ಯೂಟರ್ ಮರುಪ್ರಾರಂಭಿಸಲು Finish ಕ್ಲಿಕ್ ಮಾಡಿ.','Finish','Finish','Cancel','Cancel','wrong_name'),
 ('12246','The front speakers listed for a 2006 Ford Mustang are 6 x 8.','2006ರ ಫೋರ್ಡ್ ಮಸ್ಟಾಂಗ್ ಮುಂಭಾಗದ ಸ್ಪೀಕರ್‌ಗಳ ಗಾತ್ರ 6 x 8 ಎಂದು ನೀಡಲಾಗಿದೆ.','2006','2006','2016','2016','wrong_date'),
 ('12170','If Canada qualifies, it will play in Toronto at 8 p.m. ET.','ಕೆನಡಾ ಅರ್ಹತೆ ಪಡೆದರೆ ಟೊರೊಂಟೊದಲ್ಲಿ ರಾತ್ರಿ 8 ಗಂಟೆಗೆ ET ಸಮಯದಲ್ಲಿ ಆಡುತ್ತದೆ.','8','8','4','4','wrong_number'),
 ('14362','Accounts receivable are classified as a current asset.','ಸ್ವೀಕರಿಸಬೇಕಾದ ಖಾತೆಗಳನ್ನು ಪ್ರಸ್ತುತ ಆಸ್ತಿಯಾಗಿ ವರ್ಗೀಕರಿಸಲಾಗಿದೆ.','asset','ಆಸ್ತಿಯಾಗಿ','liability','ಬಾಧ್ಯತೆಯಾಗಿ','wrong_name'),
 ('12222','WPS stands for Wi-Fi Protected Setup.','WPS ಎಂದರೆ Wi-Fi Protected Setup.','Protected','Protected','Public','Public','wrong_name'),
 ('15202','The fifty stars represent the fifty current states.','ಐವತ್ತು ನಕ್ಷತ್ರಗಳು ಪ್ರಸ್ತುತ ಐವತ್ತು ರಾಜ್ಯಗಳನ್ನು ಪ್ರತಿನಿಧಿಸುತ್ತವೆ.','fifty','ಐವತ್ತು','sixty','ಅರವತ್ತು','wrong_number'),
 ('15573','Bromine is used for water purification.','ಬ್ರೋಮಿನ್ ಅನ್ನು ನೀರಿನ ಶುದ್ಧೀಕರಣಕ್ಕೆ ಬಳಸಲಾಗುತ್ತದೆ.','water purification','ನೀರಿನ ಶುದ್ಧೀಕರಣಕ್ಕೆ','making bread','ರೊಟ್ಟಿ ತಯಾರಿಸಲು','unsupported_addition'),
]

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sources={x['source_id']:x for x in map(json.loads,(ROOT/'data/raw/ragtruth/source_info.jsonl').read_text(encoding='utf-8').splitlines())}
    drafts={}
    for r in map(json.loads,(ROOT/'data/raw/ragtruth/response.jsonl').read_text(encoding='utf-8').splitlines()):
        if r['split']=='train': drafts.setdefault(r['source_id'],r)
    # Freeze source assignment BEFORE any claim mutation/translation.
    ordered=sorted([x[0] for x in FACTS],key=lambda s:hashlib.sha256(('review-v1:'+s).encode()).hexdigest())
    splits={s:'train' if i<6 else 'validation' if i<8 else 'test' for i,s in enumerate(ordered)}
    rows=[]
    for sid,en,kn,good_en,good_kn,bad_en,bad_kn,category in FACTS:
        original_evidence=sources[sid]['source_info']['passages']
        # Cross-language evidence is a labeled translation of the selected fact,
        # not a claim that we translated every passage or preserved all context.
        translated_evidence=kn
        for lang,good,token,bad in [('en',en,good_en,bad_en),('kn',kn,good_kn,bad_kn)]:
            evidence_language='kn' if lang=='en' else 'en'
            evidence=translated_evidence if evidence_language=='kn' else original_evidence
            changes=[('correct_claim',good,'supported',None,''),
                     (category,good.replace(token,bad,1),'contradicted' if category!='unsupported_addition' else 'insufficient',bad,good if category!='unsupported_addition' else ''),
                     ('negation',('It is not true that '+good[0].lower()+good[1:]) if lang=='en' else good+' ಇದು ನಿಜವಲ್ಲ.','contradicted',None,good),
                     ('unsupported_addition',good+(' The service costs 999 rupees.' if lang=='en' else ' ಈ ಸೇವೆಗೆ 999 ರೂಪಾಯಿ ವೆಚ್ಚವಾಗುತ್ತದೆ.'),'insufficient',
                        'The service costs 999 rupees.' if lang=='en' else 'ಈ ಸೇವೆಗೆ 999 ರೂಪಾಯಿ ವೆಚ್ಚವಾಗುತ್ತದೆ.','')]
            for kind,claim,verdict,marked,correction in changes:
                if kind=='negation': marked=claim  # Reviewers may narrow the span.
                start=claim.find(marked) if marked else None
                spans=[] if marked is None else [{'start':start,'end':start+len(marked),'text':marked}]
                rows.append({'id':f'candidate-{len(rows)+1:03d}','source_id':sid,'split':splits[sid],
                    'evidence':evidence,'evidence_language':evidence_language,'claim':claim,'claim_language':lang,
                    'proposed_verdict':verdict,'proposed_spans':spans,'proposed_correction':correction,
                    'repair_status':'proposed' if correction else 'unresolved' if verdict!='supported' else 'not_needed',
                    'case_type':kind,'origin':'synthetic_mutation' if kind!='correct_claim' else 'machine_authored_claim',
                    'translated':True,'review_status':'pending','reviewer_decision':'','reviewer_id':'',
                    'independent_review':False,'original_evidence':original_evidence,
                    'real_rag_draft':drafts[sid]['response'],'real_rag_draft_id':drafts[sid]['id'],
                    'real_rag_model':drafts[sid]['model'],
                    'source_url':'https://github.com/ParticleMedia/RAGTruth','source_revision':'c103204b9ce28d6bbad859304bf30de72b8ed8fe'})
        # Two unmodified real RAG draft excerpts; their proposed verdict is NOT gold.
        draft=drafts[sid]
        claim=re.split(r'(?<=[.!?])\s+',draft['response'])[0]
        for ev_lang,evidence in [('en',original_evidence),('kn',translated_evidence)]:
            overlapping=[s for s in draft['labels'] if s['start']<len(claim)]
            spans=[{'start':s['start'],'end':min(s['end'],len(claim)),'text':claim[s['start']:min(s['end'],len(claim))]} for s in overlapping]
            rows.append({'id':f'candidate-{len(rows)+1:03d}','source_id':sid,'split':splits[sid],
                'evidence':evidence,'evidence_language':ev_lang,'claim':claim,'claim_language':'en',
                'proposed_verdict':'insufficient' if overlapping else 'supported','proposed_spans':spans,
                'proposed_correction':'','repair_status':'unresolved' if overlapping else 'not_needed',
                'case_type':'real_rag_draft','origin':'real_rag_draft','translated':ev_lang=='kn',
                'review_status':'pending','reviewer_decision':'','reviewer_id':'','independent_review':False,
                'original_evidence':original_evidence,'real_rag_draft':draft['response'],
                'real_rag_draft_id':draft['id'],'real_rag_model':draft['model'],
                'source_url':'https://github.com/ParticleMedia/RAGTruth','source_revision':'c103204b9ce28d6bbad859304bf30de72b8ed8fe'})
    assert len(rows)==100
    for row in rows:
        for span in row['proposed_spans']:
            assert row['claim'][span['start']:span['end']]==span['text']
    with (OUT/'candidates.jsonl').open('w',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    fields=['id','source_id','split','evidence_language','claim_language','case_type','origin','translated',
            'evidence','claim','proposed_verdict','highlighted_text','proposed_correction','reviewer_decision',
            'reviewed_verdict','reviewed_spans_json','reviewed_correction','reviewer_id','independent_review','notes']
    sheet=OUT/'review_sheet.csv'
    if sheet.exists():
        print('Preserved existing review_sheet.csv; generated candidates only.')
    else:
        with sheet.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for row in rows:
                view={k:row.get(k,'') for k in fields}
                view['highlighted_text']=' | '.join(s['text'] for s in row['proposed_spans'])
                view['reviewed_spans_json']=''
                writer.writerow(view)
    cards=[]
    for row in rows:
        claim=row['claim']
        for span in sorted(row['proposed_spans'],key=lambda s:s['start'],reverse=True):
            claim=claim[:span['start']]+'⟦'+claim[span['start']:span['end']]+'⟧'+claim[span['end']:]
        cards.append('<article><h2>'+row['id']+' · '+row['split']+'</h2><p>'+html.escape(row['evidence'])+'</p><blockquote>'+html.escape(claim)+'</blockquote><p>Proposed: '+row['proposed_verdict']+'</p><p>Correction: '+html.escape(row['proposed_correction'] or 'UNRESOLVED / not needed')+'</p></article>')
    (OUT/'review_preview.html').write_text('<!doctype html><meta charset="utf-8"><title>Review candidates</title><style>body{font:18px system-ui;max-width:1000px;margin:auto;padding:24px}article{border-bottom:1px solid #aaa;padding:20px}blockquote{background:#fff3cc;padding:16px}</style><h1>100 unreviewed candidates</h1><p>Edit review_sheet.csv. These are proposed labels, not human judgments.</p>'+''.join(cards),encoding='utf-8')
    (OUT/'source_splits.json').write_text(json.dumps(splits,indent=2))
    print('100 candidates; 60 train / 20 validation / 20 test. All pending independent review.')

if __name__=='__main__':main()
