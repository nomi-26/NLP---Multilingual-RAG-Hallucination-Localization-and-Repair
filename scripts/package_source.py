"""Allowlisted source handoff: no uploads, keys, models, caches or databases."""
from pathlib import Path
import hashlib
import json
import zipfile
ROOT=Path(__file__).resolve().parents[1]
files=[p for p in ROOT.iterdir() if p.is_file() and
       (p.suffix in ('.py','.md','.html') or p.name.startswith('requirements') or p.name in ('.gitignore','.env.example','setup.ps1','model-release.json'))]
for folder,extensions in [('scripts',{'.py'}),('tests',{'.py'}),('static',{'.js','.css'}),('notebooks',{'.ipynb'})]:
    files += [p for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in extensions and '__pycache__' not in p.parts]
files += [ROOT/'data/review'/name for name in ('candidates.jsonl','reviewed.jsonl','review_sheet.csv','source_splits.json')
          if (ROOT/'data/review'/name).is_file()]
output=ROOT/'data/exports';output.mkdir(parents=True,exist_ok=True)
manifest={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
with zipfile.ZipFile(output/'claimcheck-source.zip','w',zipfile.ZIP_DEFLATED) as archive:
    for p in files:archive.write(p,p.relative_to(ROOT))
    archive.writestr('SOURCE_MANIFEST.json',json.dumps(manifest,indent=2))
(output/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
print('Source files:',len(files),'ZIP:',output/'claimcheck-source.zip')
