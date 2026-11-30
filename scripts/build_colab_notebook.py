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
The first NLI stage uses 12,000 of 392,567 Kannada rows so it fits a free runtime.
This is a bounded training run, not the entire public dataset or a final quality claim.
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
!python scripts/import_reviewed.py --splits train validation --human-confirmed
from training_data import reviewed
assert list(reviewed('train')), 'Review training cases locally, regenerate the ZIP, then upload it.'
assert list(reviewed('validation')), 'Review validation cases before training.'
# A separate test reviewer is still required for final evaluation.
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
code('''import time, json
def latest(folder):
    items = [p for p in Path(folder).glob('checkpoint-*')
             if (p/'training_manifest.json').exists() and
             any((p/name).exists() and (p/name).stat().st_size > 100_000_000
                 for name in ('model.safetensors','pytorch_model.bin'))]
    return max(items, key=lambda p:int(p.name.split('-')[-1])) if items else None

def run_visible(args):
    started = time.monotonic()
    command = [args[0], '-u', *args[1:]]
    print('Starting:', ' '.join(command), flush=True)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1)
    target = None
    for line in process.stdout:
        try: event = json.loads(line)
        except ValueError:
            print(line, end='', flush=True)
            continue
        if not isinstance(event, dict):
            continue
        if event.get('stage') == 'training': target = event['target_steps']
        if 'step' in event:
            if event['step'] == 1 or event['step'] % 25 == 0 or event['step'] == target:
                print(f"{event['task']}: {event['step']}/{target or '?'} updates, "
                      f"{(time.monotonic()-started)/60:.1f} minutes elapsed", flush=True)
        else: print(event, flush=True)
    code = process.wait()
    if code: raise RuntimeError(f'Training exited with code {code}; see output above')
    print(f'Finished after {(time.monotonic()-started)/60:.1f} minutes', flush=True)

def train(task, stage, name, init=None, batch=8, epochs=1, lr=2e-5,
          train_limit=0, validation_limit=0):
    output = SAVE/name
    if (output/'metrics.json').exists() and (output/'best'/'training_manifest.json').exists() and any(
        (output/'best'/name).exists() and (output/'best'/name).stat().st_size > 100_000_000
        for name in ('model.safetensors','pytorch_model.bin')):
        print('Already completed; using saved best checkpoint:', output/'best', flush=True)
        return output/'best'
    args = [sys.executable,'scripts/train_engine.py','--task',task,'--stage',stage,
        '--tune','full','--batch-size',str(batch),'--max-length','512',
        '--epochs',str(epochs),'--learning-rate',str(lr),
        '--train-limit',str(train_limit),'--validation-limit',str(validation_limit),'--patience','3',
        '--save-every','250','--keep-checkpoints','2','--output',str(output)]
    checkpoint = latest(output)
    if checkpoint: args += ['--resume',str(checkpoint)]
    elif init: args += ['--init-checkpoint',str(init)]
    run_visible(args)
    return output/'best' if (output/'best').exists() else latest(output)

# A bounded 12,000-row NLI epoch: 1,500 updates at batch size 8.
# The old unbounded run targets roughly 49,071 updates. Use a NEW Drive folder
# because its data fingerprint differs from this subset. If the old run saved
# a complete checkpoint, reuse its model weights with a fresh optimizer.
old_nli = latest(SAVE/'verifier-nli')
print('Existing NLI weights to reuse:', old_nli or 'none', flush=True)
nli = train('verifier','nli','verifier-nli-12k',init=old_nli,train_limit=12000,validation_limit=300)
verifier = train('verifier','claims','verifier',init=nli,batch=4,epochs=10)
''')
code('''localizer = train('localizer','claims','localizer',batch=4,epochs=3)
repair = train('repair','claims','repair',batch=2,epochs=15,lr=3e-4)
''')
code('''import shutil
EXPORT = Path('/content/export/custom'); EXPORT.mkdir(parents=True,exist_ok=True)
for task in ['verifier','localizer','repair']:
    best = SAVE/task/'best'
    best_ok = any((best/name).exists() and (best/name).stat().st_size > 100_000_000
                  for name in ('model.safetensors','pytorch_model.bin'))
    checkpoint = best if best_ok else latest(SAVE/task)
    assert checkpoint, f'{task} has no valid weight file (>100 MB) in best or saved checkpoints. Check Drive storage and rerun that training stage.'
    print(task, 'exporting', checkpoint, flush=True)
    shutil.copytree(checkpoint,EXPORT/task,dirs_exist_ok=True,
        ignore=shutil.ignore_patterns('training_state.pt'))
    assert any((EXPORT/task/name).exists() and (EXPORT/task/name).stat().st_size > 100_000_000
               for name in ('model.safetensors','pytorch_model.bin')), f'{task} copied weight file is empty'
if list(reviewed('test')):
    subprocess.run([sys.executable,'scripts/evaluate_reviewed.py','--models',str(EXPORT)],check=True)
    print((EXPORT/'evaluation.json').read_text())
else:
    print('No independent test reviews: exported checkpoints are experimental and not approved for app readiness.')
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
The backend rejects smoke checkpoints and models without independent evaluation.
With the current review sheet, exported checkpoints are experimental; do not
mark them as evaluated or bypass the readiness check. A separate reviewer must
review the 20 test rows before final evaluation and app promotion.
Training optimizer states remain on Drive for resume; the export contains inference
weights, tokenizers, and label mappings. Held-out metrics are present only after
an independent test review and successful evaluation.
''')
notebook={'cells':cells,'metadata':{'colab':{'name':'ClaimCheck_Training.ipynb'},
    'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'accelerator':'GPU'},'nbformat':4,'nbformat_minor':5}
folder=ROOT/'notebooks';folder.mkdir(exist_ok=True)
(folder/'ClaimCheck_Training.ipynb').write_text(json.dumps(notebook,ensure_ascii=False,indent=2),encoding='utf-8')
print('Wrote notebooks/ClaimCheck_Training.ipynb')
