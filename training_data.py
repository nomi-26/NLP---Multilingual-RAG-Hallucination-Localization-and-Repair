"""Training examples with explicit supervision provenance and guarded held-out data."""
from pathlib import Path
import json
from model_inputs import repair_input

ROOT=Path(__file__).resolve().parent
VERDICT_LABELS={'supported':0,'contradicted':1,'insufficient':2}
SPAN_LABELS={'O':0,'B-HALLUCINATION':1,'I-HALLUCINATION':2}

def lines(path):
    if not path.exists():return
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():yield json.loads(line)

def reviewed(split):
    for r in lines(ROOT/'data/review/reviewed.jsonl'):
        if r['split']==split and r['review_status']=='human_reviewed':
            if split=='test' and not r['independent_review']:raise ValueError('Independent held-out review required')
            yield r

def examples(task,stage,split,smoke=False,limit=None,allow_synthetic=False):
    output=[]
    def add(r):
        output.append(r)
        return limit is not None and len(output)>=limit
    if task=='verifier' and stage=='nli':
        for r in lines(ROOT/f'data/prepared/indicxnli_kn/{split}.jsonl'):
            raw=r['original']
            if add({'evidence':raw['premise'],'claim':raw['hypothesis'],'label':{0:0,1:2,2:1}[raw['label']],
                    'source_id':r['premise_group'],'origin':'official_indicxnli'}):break
    elif task=='localizer':
        # Review held-out sources originated in official RAGTruth train. Reserve
        # their entire shared-passage group from public-data training as well.
        assignments=ROOT/'data/review/source_splits.json'
        reserved={s for s,part in json.loads(assignments.read_text()).items() if part!='train'} if assignments.exists() else set()
        reserved_groups={r['source_group'] for r in lines(ROOT/'data/prepared/ragtruth_qa/train.jsonl')
                         if r['original']['source_id'] in reserved}
        for r in lines(ROOT/f'data/prepared/ragtruth_qa/{split}.jsonl'):
            if not r['span_offsets_valid']:continue
            if split=='train' and r['source_group'] in reserved_groups:continue
            raw=r['original']
            if add({'evidence':r['source']['source_info']['passages'],'claim':raw['response'],
                    'spans':raw['labels'],'source_id':r['source_group'],'origin':'official_ragtruth'}):break
        for r in reviewed(split):
            output.append({'evidence':r['evidence'],'claim':r['claim'],'spans':r['spans'],'source_id':r['source_id'],'origin':'human_reviewed'})
        if allow_synthetic:
            for r in lines(ROOT/'data/review/candidates.jsonl'):
                if r['split']==split:
                    output.append({'evidence':r['evidence'],'claim':r['claim'],'spans':r['proposed_spans'],
                        'source_id':r['source_id'],'origin':'synthetic_unreviewed'})
    else:
        for r in reviewed(split):
            output.append({'evidence':r['evidence'],'claim':r['claim'],'label':VERDICT_LABELS[r['verdict']],
                'target':r['repair_target'],'source_id':r['source_id'],'origin':'human_reviewed'})
        if (smoke and not output) or allow_synthetic:
            for r in lines(ROOT/'data/review/candidates.jsonl'):
                if r['split']!=split:continue
                output.append({'evidence':r['evidence'],'claim':r['claim'],'label':VERDICT_LABELS[r['proposed_verdict']],
                    'target':r['proposed_correction'] or ('UNRESOLVED' if r['proposed_verdict']!='supported' else r['claim']),
                    'source_id':r['source_id'],'origin':'synthetic_unreviewed' if allow_synthetic else 'unreviewed_SMOKE_ONLY'})
                if limit and len(output)>=limit:break
    if not output:raise ValueError(f'No eligible {split} examples for {task}/{stage}. Import reviewed data first.')
    return output[:limit] if limit else output

def encode_examples(tokenizer,rows,task,max_length):
    encoded=[]
    for row in rows:
        if task=='repair':
            item=repair_input(tokenizer,row['evidence'],row['claim'],max_length,padding='max_length')
            target=tokenizer(text_target=row['target'],max_length=min(96,max_length),truncation=True,padding='max_length')['input_ids']
            item['labels']=[-100 if t==tokenizer.pad_token_id else t for t in target]
            encoded.append(dict(item))
        elif task=='verifier':
            item=tokenizer(row['evidence'],row['claim'],max_length=max_length,truncation=True,padding='max_length')
            item['labels']=row['label'];encoded.append(dict(item))
        else:
            # Localizer receives claim tokens only; overflow windows preserve ALL
            # original character offsets, including spans beyond the first window.
            batch=tokenizer(row['claim'],max_length=max_length,truncation=True,padding='max_length',
                return_offsets_mapping=True,return_overflowing_tokens=True,stride=min(32,max_length//4))
            for i,offsets in enumerate(batch['offset_mapping']):
                labels=[]
                for a,b in offsets:
                    if a==b:labels.append(-100);continue
                    match=next((s for s in row['spans'] if a<s['end'] and b>s['start']),None)
                    labels.append(0 if match is None else 1 if a<=match['start']<b else 2)
                item={k:v[i] for k,v in batch.items() if k not in ('offset_mapping','overflow_to_sample_mapping')}
                item['labels']=labels;encoded.append(item)
    return encoded
