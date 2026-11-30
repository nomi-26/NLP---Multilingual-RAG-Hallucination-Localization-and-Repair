"""Convert official SciFact claim/abstract annotations to source-isolated NLI rows."""
from pathlib import Path
from collections import Counter
import json

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw/scifact'
OUT=ROOT/'data/prepared/scifact'
LABELS={'SUPPORT':'supported','CONTRADICT':'contradicted'}

def lines(name):
    return [json.loads(line) for line in (RAW/name).read_text(encoding='utf-8').splitlines() if line]

def build(claims,corpus):
    result=[]
    for claim in claims:
        evidence=claim['evidence']
        if evidence:
            for raw_id,annotations in evidence.items():
                doc_id=int(raw_id);document=corpus.get(doc_id)
                if not document:continue
                for annotation in annotations:
                    indices=annotation['sentences']
                    if not indices or any(i<0 or i>=len(document['abstract']) for i in indices):continue
                    result.append({'id':f"scifact-{claim['id']}-{doc_id}-"+'-'.join(map(str,indices)),
                        'source_id':str(doc_id),'evidence':' '.join(document['abstract'][i] for i in indices),
                        'claim':claim['claim'],'verdict':LABELS[annotation['label']],
                        'origin':'official_scifact_rationale','claim_id':claim['id'],'sentence_indices':indices})
        else:
            # Only a cited abstract with no annotated rationale supplies an
            # insufficient-evidence pair. Do not invent a contradictory label.
            for doc_id in claim['cited_doc_ids'][:1]:
                document=corpus.get(doc_id)
                if document:
                    result.append({'id':f"scifact-{claim['id']}-{doc_id}-insufficient",
                        'source_id':str(doc_id),'evidence':' '.join(document['abstract']),
                        'claim':claim['claim'],'verdict':'insufficient',
                        'origin':'derived_scifact_no_rationale','claim_id':claim['id']})
    return result

def main():
    corpus={r['doc_id']:r for r in lines('corpus.jsonl')}
    train=build(lines('claims_train.jsonl'),corpus)
    dev=build(lines('claims_dev.jsonl'),corpus)
    dev_sources={r['source_id'] for r in dev}
    excluded=sum(r['source_id'] in dev_sources for r in train)
    train=[r for r in train if r['source_id'] not in dev_sources]
    if {r['source_id'] for r in train}&dev_sources:raise ValueError('Source leakage')
    OUT.mkdir(parents=True,exist_ok=True)
    for name,rows in [('train',train),('validation',dev)]:
        (OUT/(name+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    report={'origin':'official SciFact release; insufficient pairs are derived from cited abstracts with no annotated rationale',
        'raw_archive_sha256':json.loads((RAW/'provenance.json').read_text())['archive_sha256'],
        'counts':{name:{'rows':len(rows),'sources':len({r['source_id'] for r in rows}),
            'labels':dict(Counter(r['verdict'] for r in rows))} for name,rows in [('train',train),('validation',dev)]},
        'train_rows_excluded_for_dev_source_overlap':excluded,
        'test_split':'official SciFact test labels unavailable; not used'}
    (OUT/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
