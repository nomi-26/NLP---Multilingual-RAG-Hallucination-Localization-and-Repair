"""One local CPU inference process; exits to release model RAM after generation."""
import json
import os
from pathlib import Path
import sys
import time
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model_registry import MODELS

if __name__=='__main__':
    start=time.perf_counter()
    request=json.load(sys.stdin)
    import torch
    import psutil
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.set_num_threads(2)
    path=Path(__file__).resolve().parents[1]/'data/models'/MODELS['generator']['folder']
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float16).to('cpu').eval()
    messages=[{'role':'system','content':request['payload']['system']},
              {'role':'user','content':request['payload']['user']}]
    prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    inputs=tokenizer(prompt,return_tensors='pt')
    if inputs.input_ids.shape[1]>4096:
        raise ValueError('Prompt exceeds 4096-token local CPU limit; lower top_k or shorten documents/questions.')
    with torch.inference_mode():
        output=model.generate(**inputs,max_new_tokens=request['max_new_tokens'],do_sample=False,
                              pad_token_id=tokenizer.eos_token_id)
    tokens=output[0,inputs.input_ids.shape[1]:]
    result={'draft':tokenizer.decode(tokens,skip_special_tokens=True).strip(),
            'model_version':MODELS['generator']['revision'],'finish_reason':'MAX_TOKENS' if len(tokens)>=request['max_new_tokens'] else 'STOP',
            'usage':{'input_tokens':inputs.input_ids.shape[1],'output_tokens':len(tokens)},
            'seconds':time.perf_counter()-start,'peak_rss_bytes':getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss)}
    sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))
