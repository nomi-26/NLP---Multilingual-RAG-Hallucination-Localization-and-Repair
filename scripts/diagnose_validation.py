"""Reviewed validation diagnosis only; never evaluates or promotes test checkpoints."""
import json
from collections import Counter
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from transformers import AutoTokenizer,AutoModelForTokenClassification
from sklearn.metrics import classification_report,confusion_matrix
from training_data import reviewed
from scripts.custom_infer import classify

rows=list(reviewed('validation'))
if not rows:raise SystemExit('No reviewed validation rows')
verifier=ROOT/'data/checkpoints/reviewed-verifier/best'
localizer=ROOT/'data/checkpoints/reviewed-localizer/best'
claims=classify([{'text':r['claim'],'evidence':r['evidence']} for r in rows],verifier)
tokenizer=AutoTokenizer.from_pretrained(localizer,local_files_only=True)
model=AutoModelForTokenClassification.from_pretrained(localizer,local_files_only=True).eval()
tp=fp=fn=0;examples=[]
for row,claim in zip(rows,claims):
    enc=tokenizer(claim['text'],max_length=256,stride=32,truncation=True,
        return_offsets_mapping=True,return_overflowing_tokens=True)
    positions=set()
    for i,offsets in enumerate(enc['offset_mapping']):
        inputs={k:torch.tensor([v[i]]) for k,v in enc.items() if k not in ('offset_mapping','overflow_to_sample_mapping')}
        with torch.inference_mode():labels=model(**inputs).logits.argmax(-1)[0].tolist()
        for (a,b),label in zip(offsets,labels):
            if label and a<b:positions.update(range(a,b))
    gold={i for s in row['spans'] for i in range(s['start'],s['end'])}
    tp+=len(gold&positions);fp+=len(positions-gold);fn+=len(gold-positions)
    examples.append({'id':row['id'],'language':row['claim_language'],'gold_verdict':row['verdict'],
        'predicted_verdict':claim['verdict'],'gold_characters':len(gold),'predicted_characters':len(positions),
        'correct_characters':len(gold&positions)})
labels=['supported','contradicted','insufficient']
gold=[r['verdict'] for r in rows];pred=[r['verdict'] for r in claims]
report={'scope':'reviewed validation only; no independent test evaluation','rows':len(rows),
    'sources':len({r['source_id'] for r in rows}),'languages':dict(Counter(r['claim_language'] for r in rows)),
    'verifier':{'confusion_gold_rows_pred_columns':confusion_matrix(gold,pred,labels=labels).tolist(),
        'labels':labels,'per_class':classification_report(gold,pred,labels=labels,output_dict=True,zero_division=0)},
    'localizer':{'character_true_positive':tp,'character_false_positive':fp,'character_false_negative':fn,
        'character_precision':tp/(tp+fp) if tp+fp else None,'character_recall':tp/(tp+fn) if tp+fn else None,
        'character_f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None},'examples':examples}
dest=ROOT/'data/reports/reviewed_validation_diagnostic.json';dest.parent.mkdir(exist_ok=True,parents=True)
dest.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='examples'},indent=2))
