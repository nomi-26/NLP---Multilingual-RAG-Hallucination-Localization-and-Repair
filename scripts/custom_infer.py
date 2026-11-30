"""Sequential CPU inference for promoted custom models; also used for evaluation."""
import gc
import json
import os
from pathlib import Path
import sys
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification,AutoModelForTokenClassification,AutoModelForSeq2SeqLM
from model_inputs import repair_input,INPUT_REVISION
torch.set_num_threads(2)

def classify(claims,path):
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).eval()
    for claim in claims:
        tokens=tokenizer(claim['evidence'],claim['text'],truncation=True,max_length=256,return_tensors='pt')
        with torch.no_grad():prob=model(**tokens).logits.softmax(-1)[0]
        label=int(prob.argmax());claim['verdict']=model.config.id2label[label];claim['confidence']=float(prob[label])
    del model;gc.collect()
    return claims

def infer(claims,directory,progress_path=None):
    def progress(completed,stage):
        if progress_path:Path(progress_path).write_text(json.dumps({'completed':completed,'stage':stage}),encoding='utf-8')
    paths={task:Path(directory[task]) for task in directory} if isinstance(directory,dict) else {task:Path(directory)/task for task in ('verifier','localizer','repair')}
    progress(2,'Checking claims')
    claims=classify(claims,paths['verifier'])
    progress(3,'Locating error spans')
    tokenizer=AutoTokenizer.from_pretrained(paths['localizer'],local_files_only=True)
    model=AutoModelForTokenClassification.from_pretrained(paths['localizer'],local_files_only=True).eval()
    for claim in claims:
        enc=tokenizer(claim['text'],max_length=256,stride=32,truncation=True,return_offsets_mapping=True,return_overflowing_tokens=True)
        spans=[]
        for i,offsets in enumerate(enc['offset_mapping']):
            inp={k:torch.tensor([v[i]]) for k,v in enc.items() if k not in ('offset_mapping','overflow_to_sample_mapping')}
            with torch.no_grad():pred=model(**inp).logits.argmax(-1)[0].tolist()
            for (a,b),label in zip(offsets,pred):
                if label and a<b:spans.append((a,b))
        merged=[]
        for a,b in sorted(set(spans)):
            if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
            else:merged.append((a,b))
        claim['spans']=[{'start':a+claim.get('start',0),'end':b+claim.get('start',0),'text':claim['text'][a:b]} for a,b in merged]
    del model;gc.collect()
    progress(4,'Repairing and rechecking')
    for claim in claims:claim['repair']={'status':'not_needed' if claim['verdict']=='supported' else 'unresolved'}
    if all(c['verdict']=='supported' or not c['evidence'].strip() for c in claims):return claims
    tokenizer=AutoTokenizer.from_pretrained(paths['repair'],local_files_only=True)
    model=AutoModelForSeq2SeqLM.from_pretrained(paths['repair'],local_files_only=True).eval()
    manifest_path=paths['repair']/'training_manifest.json'
    metadata=json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
    proposals=[]
    for i,claim in enumerate(claims):
        claim['repair']={'status':'not_needed' if claim['verdict']=='supported' else 'unresolved'}
        if claim['verdict']=='supported' or not claim['evidence'].strip():continue
        if metadata.get('input_revision')==INPUT_REVISION:
            inp=repair_input(tokenizer,claim['evidence'],claim['text'],256,return_tensors='pt')
        else:
            # Keep legacy installed pilots on the input format they were trained on.
            text='repair minimally using evidence; output UNRESOLVED if no supported replacement. evidence: '+claim['evidence']+' claim: '+claim['text']
            inp=tokenizer(text,max_length=256,truncation=True,return_tensors='pt')
        with torch.inference_mode():generated=model.generate(**inp,max_new_tokens=96,use_cache=True)
        correction=tokenizer.decode(generated[0],skip_special_tokens=True).strip()
        if correction and 'UNRESOLVED' not in correction.upper() and '<extra_id_' not in correction and any(c.isalnum() for c in correction):
            proposals.append({'text':correction,'evidence':claim['evidence'],'index':i})
            claim['repair']['proposal']=correction
        else:
            claim['repair']['reason']='The repair model did not produce a usable supported correction.'
    del model;gc.collect()
    if proposals:
        classify(proposals,paths['verifier'])
        for proposal in proposals:
            repair=claims[proposal['index']]['repair']
            repair['reverification']={'verdict':proposal['verdict'],'confidence':proposal['confidence']}
            if proposal['verdict']=='supported' and proposal['confidence']>=.7:
                repair.update(status='accepted',text=proposal['text'])
            else:
                repair['reason']='The proposed correction did not pass verifier rechecking.'
    return claims

if __name__=='__main__':
    request=json.load(sys.stdin)
    result=infer(request['claims'],request.get('model_directory',str(ROOT/'data/models/custom')),request.get('progress_path'))
    sys.stdout.reconfigure(encoding='utf-8');print(json.dumps(result,ensure_ascii=False))
