"""Observe real hardware/software and save a portable training baseline."""
import json
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import psutil
import torch

def inspect():
    mem=psutil.virtual_memory()
    result={'os':platform.platform(),'python':platform.python_version(),
            'cpu':platform.processor(),'logical_cpus':psutil.cpu_count(),
            'ram_total_bytes':mem.total,'ram_available_bytes':mem.available,
            'disk_free_bytes':shutil.disk_usage('.').free,'torch':torch.__version__,
            'cuda_build':torch.version.cuda,'cuda_available':torch.cuda.is_available(),
            'mps_available':torch.backends.mps.is_available(),'gpus':[]}
    for i in range(torch.cuda.device_count()):
        p=torch.cuda.get_device_properties(i)
        result['gpus'].append({'name':p.name,'total_memory_bytes':p.total_memory})
    result['gpu_memory_note']='No PyTorch-accessible GPU; dedicated display memory not verified.' if not result['gpus'] else None
    return result

if __name__=='__main__':
    result=inspect(); path=Path(__file__).resolve().parents[1]/'data/reports/hardware.json'
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
