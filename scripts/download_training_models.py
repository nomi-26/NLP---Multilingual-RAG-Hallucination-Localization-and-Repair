"""Resume official model downloads without unrelated framework weights."""
import argparse
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
from huggingface_hub import snapshot_download
from model_registry import MODELS

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',nargs='+',default=list(MODELS),choices=list(MODELS))
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    for name in args.models:
        spec=MODELS[name]; destination=root/'data/models'/spec['folder']
        print('Downloading',spec['repo'],spec['revision'],flush=True)
        snapshot_download(spec['repo'],revision=spec['revision'],local_dir=str(destination),max_workers=2,
            allow_patterns=['*.json','*.txt','*.model','README.md','LICENSE',spec['weights']])
        (destination/'download-complete.txt').write_text(spec['revision'])
        print('Ready',name,flush=True)
