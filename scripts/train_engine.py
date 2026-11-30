"""Same resumable training loop on Windows CPU and free Colab GPU."""
import argparse
import hashlib
from collections import Counter
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader,Subset
from transformers import (AutoTokenizer,AutoModelForSequenceClassification,
    AutoModelForTokenClassification,AutoModelForSeq2SeqLM,Adafactor)
from model_registry import MODELS
from training_data import examples,encode_examples,VERDICT_LABELS,SPAN_LABELS
from model_inputs import INPUT_REVISION

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--task',required=True,choices=['verifier','localizer','repair'])
    p.add_argument('--stage',default='nli',choices=['nli','claims'])
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--pilot',action='store_true',help='Bounded real-data training, not a validated production model')
    p.add_argument('--allow-synthetic',action='store_true',help='Experimental candidate labels; never count as human review')
    p.add_argument('--balance-localizer-windows',action='store_true',help='Repeat error-bearing training windows; never changes validation')
    p.add_argument('--skip-validation',action='store_true',help='Train without claiming validation when reviewed validation is unavailable')
    p.add_argument('--steps',type=int,default=0,help='0 = one complete epoch; smoke defaults to 2 steps')
    p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--max-length',type=int,default=128)
    p.add_argument('--learning-rate',type=float,default=2e-5)
    p.add_argument('--tune',choices=['last_layer','decoder','full'],default='full')
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--patience',type=int,default=3)
    p.add_argument('--validation-limit',type=int,default=128,help='0 uses the complete eligible validation split')
    p.add_argument('--train-limit',type=int,default=0,help='0 uses the full train split; use a bounded subset for free Colab')
    p.add_argument('--output',required=True)
    p.add_argument('--resume')
    p.add_argument('--init-checkpoint')
    p.add_argument('--save-every',type=int,default=250)
    p.add_argument('--keep-checkpoints',type=int,default=2)
    args=p.parse_args()
    print(json.dumps({'stage':'starting','task':args.task,'dataset':args.stage,'train_limit':args.train_limit,
        'validation_limit':args.validation_limit,'output':args.output}),flush=True)
    start=time.perf_counter();process=psutil.Process();ram_before=psutil.virtual_memory().available
    torch.set_num_threads(2);torch.manual_seed(41);np.random.seed(41);random.seed(41)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cpu' and not args.smoke and args.tune=='full':
        raise SystemExit('Full CPU fine-tuning is disabled on this 8 GB laptop. Use the free Colab notebook, or an explicitly bounded --smoke run.')
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    spec=MODELS['repair' if args.task=='repair' else 'xlmr']
    base=ROOT/'data/models'/spec['folder']
    source=Path(args.resume or args.init_checkpoint or base)
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True,use_fast=True)
    label_map=VERDICT_LABELS if args.task=='verifier' else SPAN_LABELS if args.task=='localizer' else {'unresolved':'UNRESOLVED'}
    kwargs={'local_files_only':True}
    if args.task!='repair':kwargs.update(num_labels=3,id2label={v:k for k,v in label_map.items()},label2id=label_map)
    cls={'verifier':AutoModelForSequenceClassification,'localizer':AutoModelForTokenClassification,'repair':AutoModelForSeq2SeqLM}[args.task]
    model=cls.from_pretrained(source,**kwargs).to(device)
    print(json.dumps({'stage':'model_loaded','task':args.task,'device':device,'source':str(source)}),flush=True)
    if args.tune=='last_layer':
        for name,param in model.named_parameters():
            param.requires_grad = ('encoder.layer.11.' in name or 'classifier' in name) if args.task!='repair' else 'decoder.block.7.' in name
    elif args.tune=='decoder':
        if args.task!='repair':raise ValueError('Decoder training is only for repair')
        for name,param in model.named_parameters():param.requires_grad=name.startswith('decoder.')
    elif hasattr(model,'gradient_checkpointing_enable'):model.gradient_checkpointing_enable()
    if hasattr(model.config,'use_cache'):model.config.use_cache=False
    row_limit=8 if args.smoke else args.train_limit or (128 if args.pilot and args.task=='verifier' and args.stage=='nli' else None)
    train_rows=examples(args.task,args.stage,'train',args.smoke,limit=row_limit,allow_synthetic=args.allow_synthetic)
    if args.pilot:
        reviewed_rows=[r for r in train_rows if r['origin']=='human_reviewed']
        synthetic_rows=[r for r in train_rows if r['origin']=='synthetic_unreviewed']
        public_rows=[r for r in train_rows if r['origin'] not in ('human_reviewed','synthetic_unreviewed')]
        train_rows=reviewed_rows+synthetic_rows[:32]+public_rows[:max(0,128-len(reviewed_rows)-min(32,len(synthetic_rows)))]
    if args.task=='localizer' and not args.smoke and not args.allow_synthetic:
        from training_data import reviewed
        if not any(r['claim_language']=='kn' for r in reviewed('train')):
            raise ValueError('Reviewed Kannada spans are required for the full bilingual localizer.')
    valid_rows=[] if args.skip_validation else examples(args.task,args.stage,'validation',args.smoke,limit=4 if args.smoke else 16 if args.pilot else args.validation_limit or None,allow_synthetic=args.allow_synthetic)
    if args.task=='localizer' and not args.smoke and not args.allow_synthetic:
        from training_data import reviewed
        reviewed_validation=[{'evidence':r['evidence'],'claim':r['claim'],'spans':r['spans'],
            'source_id':r['source_id'],'origin':'human_reviewed'} for r in reviewed('validation')]
        if reviewed_validation:valid_rows=reviewed_validation
    digest=hashlib.sha256()
    for row in train_rows:digest.update(json.dumps(row,sort_keys=True,ensure_ascii=False).encode('utf-8'))
    training_fingerprint=digest.hexdigest()
    # Official source assignments already isolate these sets; enforce again here.
    assert not ({r['source_id'] for r in train_rows}&{r['source_id'] for r in valid_rows})
    class LazyExamples:
        def __len__(self):return len(train_rows)
        def __getitem__(self,index):return encode_examples(tokenizer,[train_rows[index]],args.task,args.max_length)[0]
    train=encode_examples(tokenizer,train_rows,args.task,args.max_length) if args.task=='localizer' else LazyExamples()
    if args.task=='localizer' and args.balance_localizer_windows:
        positives=[item for item in train if any(label>0 for label in item['labels'])]
        negatives=[item for item in train if not any(label>0 for label in item['labels'])]
        if not positives:raise ValueError('No error-bearing windows to balance')
        train=positives*4+negatives[:len(positives)*2]
        print(json.dumps({'balanced_training_windows':len(train),'positive_windows':len(positives),'negative_windows':len(negatives)}),flush=True)
    class_weights=None
    if args.task!='repair':
        counts=Counter(label for row in train for label in row['labels'] if label!=-100) if args.task=='localizer' else Counter(r['label'] for r in train_rows)
        weights=[min(10.,sum(counts.values())/(3*max(1,counts.get(i,0)))) for i in range(3)]
        class_weights=torch.tensor(weights,device=device)
    valid=encode_examples(tokenizer,valid_rows,args.task,args.max_length)
    print(json.dumps({'stage':'data_ready','task':args.task,'train_rows':len(train_rows),
        'validation_rows':len(valid_rows),'train_batches':(len(train)+args.batch_size-1)//args.batch_size,
        'validation_batches':len(valid)}),flush=True)
    def collate(rows):return {k:torch.tensor([r[k] for r in rows],device=device) for k in rows[0]}
    # Stable order permits exact batch-position resume; all RNG states are saved.
    loader=DataLoader(train,batch_size=args.batch_size,shuffle=False,collate_fn=collate)
    optimizer=Adafactor([p for p in model.parameters() if p.requires_grad],lr=args.learning_rate,
                       relative_step=False,scale_parameter=False,warmup_init=False)
    completed=0;best_validation_loss=float('inf');epochs_without_improvement=0
    if args.resume:
        prior=json.loads((Path(args.resume)/'training_manifest.json').read_text())
        if prior.get('input_revision')!=INPUT_REVISION:raise ValueError('Input format changed; start a fresh run.')
        for key in ('task','stage','tune','batch_size','max_length','learning_rate','smoke','balance_localizer_windows','train_limit'):
            previous=prior.get('settings',{}).get(key)
            if previous is not None and previous != getattr(args,key):
                raise ValueError(f'Resume setting {key} changed; use the original settings or a new output folder.')
        if prior.get('training_fingerprint') and prior['training_fingerprint']!=training_fingerprint:
            raise ValueError('Training data changed since checkpoint; start a new run instead of resuming.')
        saved=torch.load(Path(args.resume)/'training_state.pt',map_location=device,weights_only=False)
        optimizer.load_state_dict(saved['optimizer']);completed=saved['step']
        best_validation_loss=saved.get('best_validation_loss',float('inf'));epochs_without_improvement=saved.get('epochs_without_improvement',0)
        torch.set_rng_state(saved['torch_rng'].cpu());random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng'])
        if device=='cuda' and saved.get('cuda_rng') is not None:torch.cuda.set_rng_state_all(saved['cuda_rng'])
    target=args.steps or (2 if args.smoke else len(loader)*args.epochs)
    print(json.dumps({'stage':'training','task':args.task,'start_step':completed,'target_steps':target,
        'save_every':args.save_every,'steps_per_epoch':len(loader)}),flush=True)
    losses=[];step_seconds=[]
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable==0:raise ValueError('No trainable parameters')
    def save(step):
        destination=output/f'checkpoint-{step}'
        destination.mkdir(parents=True,exist_ok=True)
        model.save_pretrained(destination);tokenizer.save_pretrained(destination)
        torch.save({'step':step,'optimizer':optimizer.state_dict(),'torch_rng':torch.get_rng_state(),
                    'best_validation_loss':best_validation_loss,'epochs_without_improvement':epochs_without_improvement,
                    'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
                    'cuda_rng':torch.cuda.get_rng_state_all() if device=='cuda' else None},destination/'training_state.pt')
        (destination/'label_mapping.json').write_text(json.dumps(label_map,indent=2))
        (destination/'training_manifest.json').write_text(json.dumps({'task':args.task,'stage':args.stage,
            'smoke_only':args.smoke,'pilot_only':args.pilot,'tune':args.tune,'base_revision':spec['revision'],'base_repo':spec['repo'],
            'training_fingerprint':training_fingerprint,'input_revision':INPUT_REVISION,
            'steps':step,'human_reviewed_count':sum(r['origin']=='human_reviewed' for r in train_rows),
            'synthetic_unreviewed_count':sum(r['origin']=='synthetic_unreviewed' for r in train_rows),
            'selection_validation_loss':best_validation_loss if best_validation_loss<float('inf') else None,
            'final_evaluation_completed':False,'settings':vars(args)},indent=2))
        # Only prune this run's verified checkpoint directories after a new save.
        checkpoints=sorted([d for d in output.glob('checkpoint-*') if d.name.removeprefix('checkpoint-').isdigit()
                            and (d/'training_manifest.json').exists()],key=lambda d:int(d.name.split('-')[-1]))
        for old in checkpoints[:-max(1,args.keep_checkpoints)]:
            if not old.resolve().is_relative_to(output.resolve()):raise ValueError('Unsafe checkpoint path')
            previous=json.loads((old/'training_manifest.json').read_text())
            if previous.get('task')==args.task and previous.get('stage')==args.stage:shutil.rmtree(old)
        return destination
    def validation_loss():
        model.eval();losses=[]
        with torch.no_grad():
            for batch in DataLoader(valid,batch_size=1,collate_fn=collate):losses.append(float(model(**batch).loss))
        model.train();return sum(losses)/len(losses)
    model.train();early_stopped=False
    while completed<target:
        epoch=completed//len(loader)
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(41+epoch)).tolist()
        epoch_loader=DataLoader(Subset(train,order),batch_size=args.batch_size,collate_fn=collate,
            generator=torch.Generator().manual_seed(2041+epoch))
        offset=completed%len(loader)
        for index,batch in enumerate(epoch_loader):
            if index<offset:continue
            tick=time.perf_counter();optimizer.zero_grad(set_to_none=True)
            result=model(**batch)
            loss=result.loss if class_weights is None else torch.nn.functional.cross_entropy(result.logits.reshape(-1,3),batch['labels'].reshape(-1),weight=class_weights,ignore_index=-100)
            if not torch.isfinite(loss):raise ValueError('Non-finite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0);optimizer.step()
            completed+=1;losses.append(float(loss.detach()));step_seconds.append(time.perf_counter()-tick)
            print(json.dumps({'task':args.task,'step':completed,'loss':losses[-1],'seconds':step_seconds[-1]}),flush=True)
            if completed%args.save_every==0:save(completed)
            if completed>=target:break
        if valid and not args.smoke:
            measured=validation_loss()
            if measured<best_validation_loss:
                best_validation_loss=measured;epochs_without_improvement=0
                selected=save(completed)
                shutil.copytree(selected,output/'best',dirs_exist_ok=True,ignore=shutil.ignore_patterns('training_state.pt'))
            else:epochs_without_improvement+=1
            print(json.dumps({'epoch':epoch+1,'validation_loss':measured,'best_validation_loss':best_validation_loss}),flush=True)
            if epochs_without_improvement>=args.patience:
                early_stopped=True;break
    model.eval();eval_loss=[];gold=[];pred=[]
    with torch.no_grad():
        for batch in DataLoader(valid,batch_size=1,collate_fn=collate):
            result=model(**batch);eval_loss.append(float(result.loss))
            if args.task!='repair':
                mask=batch['labels']!=-100
                gold.extend(batch['labels'][mask].cpu().tolist());pred.extend(result.logits.argmax(-1)[mask].cpu().tolist())
    metrics={'task':args.task,'stage':args.stage,'run_type':'smoke' if args.smoke else 'training',
        'tune':args.tune,'device':device,'trainable_parameters':trainable,'completed_steps':completed,
        'total_seconds':time.perf_counter()-start,'step_seconds':step_seconds,'train_loss':losses,
        'validation_loss':sum(eval_loss)/len(eval_loss) if eval_loss else None,'ram_available_before_bytes':ram_before,
        'peak_process_rss_bytes':getattr(process.memory_info(),'peak_wset',process.memory_info().rss),
        'gpu_peak_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else 0,
        'origins':dict(Counter(r['origin'] for r in train_rows)),
        'final_evaluation':'NOT PERFORMED: requires independently reviewed held-out cases',
        'full_training_note':'Timings apply only to this device and trainable parameter set, not other training configurations.',
        'not_a_quality_claim':args.smoke or args.pilot or args.skip_validation}
    metrics.update(early_stopped=early_stopped,best_validation_loss=best_validation_loss if valid else None,
        selected_checkpoint=str(output/'best') if (output/'best').exists() else None,input_revision=INPUT_REVISION)
    if gold:
        from sklearn.metrics import f1_score,accuracy_score
        metrics.update(validation_accuracy=accuracy_score(gold,pred),validation_macro_f1=f1_score(gold,pred,labels=[0,1,2],average='macro',zero_division=0))
    if args.task=='repair' and valid:
        batch=collate([valid[0]]);batch.pop('labels')
        with torch.no_grad():predicted=model.generate(**batch,max_new_tokens=24)
        metrics['smoke_generation']=tokenizer.decode(predicted[0],skip_special_tokens=True)
    checkpoint=save(completed)
    metrics['compute_seconds']=metrics['total_seconds']
    metrics['total_seconds']=time.perf_counter()-start
    metrics['measurement_scope']='Loading, training, validation and checkpoint saving; peak RSS is process memory, not total system use.'
    metrics['checkpoint']=str(checkpoint)
    (output/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'stage':'finished','task':args.task,'dataset':args.stage,
        'completed_steps':completed,'validation_loss':metrics.get('validation_loss'),
        'validation_accuracy':metrics.get('validation_accuracy'),
        'validation_macro_f1':metrics.get('validation_macro_f1'),
        'checkpoint':str(checkpoint),'metrics_file':str(output/'metrics.json')}),flush=True)

if __name__=='__main__':main()
