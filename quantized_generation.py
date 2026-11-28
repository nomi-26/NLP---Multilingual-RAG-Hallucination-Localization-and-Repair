"""One CPU-only llama.cpp request, then release the process/model RAM."""
from pathlib import Path
import json
import socket
import subprocess
import time
import psutil
import requests

ROOT=Path(__file__).resolve().parent
MODEL=ROOT/'data/models/qwen3-4b-gguf/Qwen3-4B-Q4_K_M.gguf'
REPO='Qwen/Qwen3-4B-GGUF'
REVISION='bc640142c66e1fdd12af0bd68f40445458f3869b'

def generate(payload,max_new_tokens):
    binary=ROOT/'data/tools/llama.cpp/llama-server.exe'
    if not binary.exists() or not MODEL.exists():raise FileNotFoundError('Run scripts/download_quantized_generator.py')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    logdir=ROOT/'logs';logdir.mkdir(exist_ok=True)
    start=time.perf_counter()
    with (logdir/'local-generator.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen([str(binary),'-m',str(MODEL),'-c','4096','-t','2','-tb','2','-ngl','0','-b','128','-ub','64',
            '--host','127.0.0.1','--port',str(port),'--reasoning','off','--reasoning-budget','0'],
            stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            url=f'http://127.0.0.1:{port}'
            deadline=time.monotonic()+180
            while time.monotonic()<deadline:
                if process.poll() is not None:raise RuntimeError('Local runtime exited; inspect logs/local-generator.log')
                try:
                    if requests.get(url+'/health',timeout=2).ok:break
                except requests.RequestException:pass
                time.sleep(.25)
            else:raise TimeoutError('Local model startup timed out')
            startup_seconds=time.perf_counter()-start
            request_start=time.perf_counter()
            response=requests.post(url+'/v1/chat/completions',json={
                'messages':[{'role':'system','content':payload['system']},{'role':'user','content':payload['user']}],
                'max_tokens':max_new_tokens,'temperature':0,'stream':False,
                'chat_template_kwargs':{'enable_thinking':False}},timeout=600)
            response.raise_for_status();body=response.json();choice=body['choices'][0]
            memory=psutil.Process(process.pid).memory_info()
            return {'draft':choice['message']['content'],'finish_reason':'MAX_TOKENS' if choice['finish_reason']=='length' else 'STOP',
                    'usage':body.get('usage',{}),'model_version':REVISION,'quantization':'Q4_K_M',
                    'seconds':time.perf_counter()-start,'model_startup_seconds':startup_seconds,
                    'generation_request_seconds':time.perf_counter()-request_start,
                    'peak_rss_bytes':getattr(memory,'peak_wset',memory.rss)}
        finally:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait()
