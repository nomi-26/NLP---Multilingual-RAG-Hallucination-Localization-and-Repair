"""Official Qwen 4B quantized weights and portable llama.cpp CPU runtime."""
from pathlib import Path
import hashlib
import json
import os
import zipfile
import requests
os.environ['HF_HUB_DISABLE_XET']='1'
from huggingface_hub import hf_hub_download

ROOT=Path(__file__).resolve().parents[1]
MODEL_REPO='Qwen/Qwen3-4B-GGUF'
REVISION='bc640142c66e1fdd12af0bd68f40445458f3869b'
RELEASE='b12812'

if __name__=='__main__':
    target=ROOT/'data/tools/llama.cpp';target.mkdir(parents=True,exist_ok=True)
    archive=target/'runtime.zip'
    url=f'https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/llama-{RELEASE}-bin-win-cpu-x64.zip'
    if not archive.exists():
        with requests.get(url,stream=True,timeout=(20,90)) as r:
            r.raise_for_status()
            with archive.with_suffix('.part').open('wb') as f:
                for block in r.iter_content(1024*1024):f.write(block)
        archive.with_suffix('.part').replace(archive)
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            resolved=(target/entry.filename).resolve()
            if not resolved.is_relative_to(target.resolve()):raise ValueError('Unsafe archive path')
        z.extractall(target)
    print('CPU runtime extracted',flush=True)
    modeldir=ROOT/'data/models/qwen3-4b-gguf'
    hf_hub_download(MODEL_REPO,filename='Qwen3-4B-Q4_K_M.gguf',revision=REVISION,local_dir=modeldir)
    manifest={'model':MODEL_REPO,'revision':REVISION,'quantization':'Q4_K_M',
              'runtime_release':RELEASE,'runtime_url':url,'runtime_archive_sha256':digest}
    (modeldir/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Quantized generator downloaded',flush=True)
