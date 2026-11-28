"""Final evaluation exclusively on independently reviewed source-held-out cases."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training_data import reviewed,VERDICT_LABELS
from custom_infer import infer
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix

def main():
    p=argparse.ArgumentParser();p.add_argument('--models',required=True);args=p.parse_args()
    directory=Path(args.models)
    test=list(reviewed('test'))
    if not test:raise SystemExit('Final evaluation blocked: no independently reviewed held-out cases.')
    train=list(reviewed('train'));validation=list(reviewed('validation'))
    assert not ({r['source_id'] for r in test}&{r['source_id'] for r in train+validation})
    for task in ('verifier','localizer','repair'):
        manifest=json.loads((directory/task/'training_manifest.json').read_text())
        if manifest['smoke_only']:raise SystemExit('Smoke checkpoints cannot be used for final evaluation.')
    predictions=infer([{'text':r['claim'],'start':0,'end':len(r['claim']),'evidence':r['evidence']} for r in test],directory)
    gold=[VERDICT_LABELS[r['verdict']] for r in test]
    pred=[VERDICT_LABELS[r['verdict']] for r in predictions]
    tp=fp=fn=repair_correct=repair_count=0
    for row,prediction in zip(test,predictions):
        actual={i for s in row['spans'] for i in range(s['start'],s['end'])}
        guessed={i for s in prediction['spans'] for i in range(s['start'],s['end'])}
        tp+=len(actual&guessed);fp+=len(guessed-actual);fn+=len(actual-guessed)
        if row['verdict']!='supported':
            repair_count+=1
            value=prediction['repair'].get('text','UNRESOLVED')
            repair_correct+=value==row['repair_target']
    metrics={'evaluation':'independently_reviewed_source_held_out','rows':len(test),
        'sources':len({r['source_id'] for r in test}),'reviewers':sorted({r['reviewer_id'] for r in test if r.get('reviewer_id')}),
        'accuracy':accuracy_score(gold,pred),'macro_f1':f1_score(gold,pred,labels=[0,1,2],average='macro',zero_division=0),
        'confusion_matrix':confusion_matrix(gold,pred,labels=[0,1,2]).tolist(),
        'span_character_precision':tp/max(1,tp+fp),'span_character_recall':tp/max(1,tp+fn),
        'span_character_f1':2*tp/max(1,2*tp+fp+fn),
        'repair_exact_match':repair_correct/max(1,repair_count),'repair_cases':repair_count,
        'limitation':'Small pilot; scores do not establish broad generalization.'}
    (directory/'evaluation.json').write_text(json.dumps(metrics,indent=2))
    (directory/'predictions.jsonl').write_text(''.join(json.dumps({'id':r['id'],'prediction':v},ensure_ascii=False)+'\n' for r,v in zip(test,predictions)),encoding='utf-8')
    for task in ('verifier','localizer','repair'):
        path=directory/task/'training_manifest.json';manifest=json.loads(path.read_text())
        manifest['final_evaluation_completed']=True;manifest['evaluation']=metrics
        path.write_text(json.dumps(manifest,indent=2))
    print(json.dumps(metrics,indent=2))

if __name__=='__main__':main()
