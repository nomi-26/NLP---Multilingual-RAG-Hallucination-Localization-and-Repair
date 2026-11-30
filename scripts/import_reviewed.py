"""Validate reviewer decisions and export ONLY accepted, attributed review rows."""
from pathlib import Path
import argparse
import csv
import json
ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--splits',nargs='+',choices=('train','validation','test'),default=['train','validation','test'],
        help='Import selected reviewed splits; test always requires independent review')
    parser.add_argument('--human-confirmed',action='store_true',
        help='Reviewer personally checked AI-assisted rows against evidence')
    args=parser.parse_args()
    folder=ROOT/'data/review'
    originals={r['id']:r for r in map(json.loads,(folder/'candidates.jsonl').read_text(encoding='utf-8').splitlines())}
    accepted=[]
    with (folder/'review_sheet.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['split'] not in args.splits:continue
            decision=row['reviewer_decision'].strip().lower()
            if decision in ('','pending','reject'):continue
            if decision not in ('accept','edit'):raise ValueError('Decision must be accept, edit, or reject: '+row['id'])
            if row.get('reviewer_id','').strip()=='claude-ai-review' and not args.human_confirmed:
                raise ValueError('AI-assisted row needs explicit human confirmation: '+row['id'])
            record=dict(originals[row['id']])
            for field in ('source_id','split','evidence','claim'):
                if row[field]!=str(record[field]):raise ValueError(f'{field} changed; offsets/source split would be invalid: '+row['id'])
            verdict=row['reviewed_verdict'].strip() or (record['proposed_verdict'] if decision=='accept' else '')
            if verdict not in ('supported','contradicted','insufficient'):raise ValueError('Reviewed verdict required: '+row['id'])
            spans=json.loads(row['reviewed_spans_json']) if row['reviewed_spans_json'].strip() else record['proposed_spans'] if decision=='accept' else None
            if spans is None:raise ValueError('Edited row requires reviewed_spans_json, possibly []: '+row['id'])
            for span in spans:
                if not (0<=span['start']<span['end']<=len(record['claim'])) or record['claim'][span['start']:span['end']]!=span['text']:
                    raise ValueError('Span does not match original claim: '+row['id'])
            if verdict=='supported' and spans:raise ValueError('Supported claim cannot have error spans')
            correction=row['reviewed_correction'].strip() or (record['proposed_correction'] if decision=='accept' else '')
            independent=row['independent_review'].strip().lower() in ('true','yes','1')
            if record['split']=='test' and not independent:
                raise ValueError('Test cases require an independent reviewer: '+row['id'])
            record.update(review_status='human_reviewed',reviewer_decision=decision,reviewer_id=row.get('reviewer_id','').strip() or None,
                review_assistance='claude' if row.get('reviewer_id','').strip()=='claude-ai-review' else None,
                human_confirmation=args.human_confirmed,
                independent_review=independent,verdict=verdict,spans=spans,correction=correction,
                repair_target=correction if correction else 'UNRESOLVED' if verdict!='supported' else record['claim'])
            accepted.append(record)
    target=folder/'reviewed.jsonl'
    train_reviewers={r['reviewer_id'] for r in accepted if r['split'] in ('train','validation') and r['reviewer_id']}
    if any(r['reviewer_id'] and r['reviewer_id'] in train_reviewers for r in accepted if r['split']=='test'):
        raise ValueError('Held-out test requires a different reviewer from training/validation.')
    target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in accepted),encoding='utf-8')
    print('Imported',len(accepted),'human-reviewed records. Unreviewed candidates excluded.')

if __name__=='__main__':main()
