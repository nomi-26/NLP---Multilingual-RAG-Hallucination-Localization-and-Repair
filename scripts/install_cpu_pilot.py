"""Install completed reviewed-data pilots, explicitly marked experimental."""
from pathlib import Path
import json
import shutil
ROOT=Path(__file__).resolve().parents[1]
for task in ('verifier','localizer','repair'):
    output=ROOT/'data/checkpoints'/('pilot-'+task)
    metrics=json.loads((output/'metrics.json').read_text(encoding='utf-8'))
    checkpoint=Path(metrics['checkpoint'])
    manifest=json.loads((checkpoint/'training_manifest.json').read_text())
    assert manifest['pilot_only'] and not manifest['smoke_only']
    assert manifest['human_reviewed_count']>0 and manifest['steps']>2
    destination=ROOT/'data/models/custom'/task
    destination.mkdir(parents=True,exist_ok=True)
    for source in checkpoint.iterdir():
        if source.is_file() and source.name!='training_state.pt':shutil.copy2(source,destination/source.name)
    manifest['experimental_use']=True
    manifest['final_evaluation_completed']=False
    manifest['limitation']='Bounded CPU last-layer pilot. No reviewed validation/test evaluation. Predictions and repairs may be wrong.'
    (destination/'training_manifest.json').write_text(json.dumps(manifest,indent=2))
    shutil.copy2(output/'metrics.json',destination/'metrics.json')
    print('Installed experimental',task,'steps',manifest['steps'])
