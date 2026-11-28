"""Create the free-GPU training notebook from the same local scripts."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
cells=[]
def markdown(text):cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(True)})
def code(text):cells.append({'cell_type':'code','metadata':{},'source':text.splitlines(True),'execution_count':None,'outputs':[]})
markdown('''# ClaimCheck: free Colab training
Select **Runtime > Change runtime type > T4 GPU** (free). Do not purchase compute.
If a free GPU is unavailable, stop and try later. Upload the refreshed
`claimcheck-colab.zip` created after your reviews. These cells use the same scripts
as the Windows project. All optimizer checkpoints persist to your Google Drive.
No Gemini key, paid provider, Docker, or CUDA installation on your laptop is needed.
''')
code('''from google.colab import files
from pathlib import Path
import zipfile, os
uploaded = files.upload()  # Choose claimcheck-colab.zip only
root = Path('/content/claimcheck'); root.mkdir(exist_ok=True)
with zipfile.ZipFile('claimcheck-colab.zip') as z:
    for member in z.infolist():
        assert (root / member.filename).resolve().is_relative_to(root.resolve())
    z.extractall(root)
os.chdir(root)
''')
code('''%pip install -q -r requirements-training.txt
import torch
assert torch.cuda.is_available(), 'Select a free T4 GPU runtime; do not run full training on CPU.'
!python scripts/inspect_hardware.py
''')
code('''from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
SAVE = Path('/content/drive/MyDrive/ClaimCheck/checkpoints-v2')
SAVE.mkdir(parents=True, exist_ok=True)
print('Persistent checkpoint folder:', SAVE)
''')
code('''!python scripts/prepare_training_data.py
!python scripts/download_training_models.py --models xlmr repair
!python scripts/import_reviewed.py
from training_data import reviewed
assert list(reviewed('train')), 'Review training cases locally, regenerate the ZIP, then upload it.'
assert list(reviewed('validation')), 'Review validation cases before training.'
# Test reviews are required at evaluation/export, not used to train or tune.
assert any(r['claim_language']=='kn' for r in reviewed('train')), 'Reviewed Kannada spans required.'
''')
markdown('''## Smoke checks and measured settings
Run these small tests first. Read their metrics before the full jobs. Local Windows
smokes updated only final layers; the GPU jobs below tune the full models. Smoke
scores are not final quality measurements. Check available Drive space: the code
retains only the two latest checkpoints per job.
''')
code('''import subprocess, sys
for task, stage in [('verifier','nli'),('localizer','claims'),('repair','claims')]:
    subprocess.run([sys.executable,'scripts/train_engine.py','--task',task,'--stage',stage,
        '--smoke','--steps','2','--tune','full','--batch-size','1','--max-length','128',
        '--output',f'/content/smoke-{task}'],check=True)
''')
code('''def latest(folder):
    items = list(Path(folder).glob('checkpoint-*'))
    return max(items, key=lambda p:int(p.name.split('-')[-1])) if items else None

def train(task, stage, name, init=None, batch=8, epochs=1, lr=2e-5):
    output = SAVE/name
    args = [sys.executable,'scripts/train_engine.py','--task',task,'--stage',stage,
        '--tune','full','--batch-size',str(batch),'--max-length','512',
        '--epochs',str(epochs),'--learning-rate',str(lr),'--validation-limit','0','--patience','3',
        '--save-every','250','--keep-checkpoints','2','--output',str(output)]
    checkpoint = latest(output)
    if checkpoint: args += ['--resume',str(checkpoint)]
    elif init: args += ['--init-checkpoint',str(init)]
    subprocess.run(args,check=True)
    return output/'best' if (output/'best').exists() else latest(output)

# One complete public-data epoch. If free runtime disconnects, rerun this cell:
# completed batches and optimizer/RNG state resume from Drive.
nli = train('verifier','nli','verifier-nli')
verifier = train('verifier','claims','verifier',init=nli,batch=4,epochs=10)
''')
code('''localizer = train('localizer','claims','localizer',batch=4,epochs=3)
repair = train('repair','claims','repair',batch=2,epochs=15,lr=3e-4)
''')
code('''import shutil
EXPORT = Path('/content/export/custom'); EXPORT.mkdir(parents=True,exist_ok=True)
for task in ['verifier','localizer','repair']:
    checkpoint = SAVE/task/'best' if (SAVE/task/'best').exists() else latest(SAVE/task)
    assert checkpoint, f'Missing completed {task} checkpoint'
    shutil.copytree(checkpoint,EXPORT/task,dirs_exist_ok=True,
        ignore=shutil.ignore_patterns('training_state.pt'))
subprocess.run([sys.executable,'scripts/evaluate_reviewed.py','--models',str(EXPORT)],check=True)
print((EXPORT/'evaluation.json').read_text())
''')
code('''archive = shutil.make_archive('/content/claimcheck-models','zip','/content/export')
shutil.copy2(archive,'/content/drive/MyDrive/ClaimCheck/claimcheck-models.zip')
files.download(archive)
print('Unzip on Windows so data/models/custom/verifier, localizer and repair exist.')
''')
markdown('''## Back in VS Code
Extract `claimcheck-models.zip` into the project `data/models` folder. The resulting
paths must be `data/models/custom/verifier/config.json`,
`data/models/custom/localizer/config.json`, and `data/models/custom/repair/config.json`.
Run `.\\.venv\\Scripts\\python.exe .\\app.py` from the project folder, open
http://127.0.0.1:8000/#workspace, and select the custom pipeline. The backend rejects
smoke checkpoints and models without the independent-evaluation manifest.
Training optimizer states remain on Drive for resume; the export contains inference
weights, tokenizers, label mappings, manifests and held-out metrics.
''')
notebook={'cells':cells,'metadata':{'colab':{'name':'ClaimCheck_Training.ipynb'},
    'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'accelerator':'GPU'},'nbformat':4,'nbformat_minor':5}
folder=ROOT/'notebooks';folder.mkdir(exist_ok=True)
(folder/'ClaimCheck_Training.ipynb').write_text(json.dumps(notebook,ensure_ascii=False,indent=2),encoding='utf-8')
print('Wrote notebooks/ClaimCheck_Training.ipynb')
