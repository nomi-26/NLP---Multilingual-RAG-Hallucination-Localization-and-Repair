"""Small authored diagnostic; never label these as independent final evaluation."""
from pathlib import Path
import json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
from model_inputs import repair_input
torch.set_num_threads(2)
checkpoint=Path(json.loads((ROOT/'data/checkpoints/repair-v2/metrics.json').read_text())['checkpoint'])
tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
model=AutoModelForSeq2SeqLM.from_pretrained(checkpoint,local_files_only=True).eval()
cases=[{'claim':'The library closes at 8 PM.','evidence':'The library closes at 6 PM.','target':'The library closes at 6 PM.'},
       {'claim':'The library closes at 6 PM.','evidence':'The library closes at 6 PM.','target':'The library closes at 6 PM.'},
       {'claim':'The library director is Ravi.','evidence':'The library closes at 6 PM.','target':'UNRESOLVED'}]
for case in cases:
    start=time.perf_counter();inputs=repair_input(tokenizer,case['evidence'],case['claim'],192,return_tensors='pt')
    with torch.inference_mode():output=model.generate(**inputs,max_new_tokens=64,use_cache=True)
    case['prediction']=tokenizer.decode(output[0],skip_special_tokens=True)
    case['seconds']=time.perf_counter()-start;case['exact_match']=case['prediction'].strip()==case['target']
report={'checkpoint':str(checkpoint),'independent_evaluation':False,'authored_cases':cases,
        'exact_matches':sum(c['exact_match'] for c in cases),'cases':len(cases)}
(ROOT/'data/reports/repair_v2_diagnostic.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
