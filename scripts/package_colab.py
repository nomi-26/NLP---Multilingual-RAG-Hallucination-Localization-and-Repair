"""Make a small source/review bundle; never include keys, weights or raw downloads."""
from pathlib import Path
import zipfile
ROOT=Path(__file__).resolve().parents[1]

def main():
    output=ROOT/'data/exports/claimcheck-colab.zip';output.parent.mkdir(parents=True,exist_ok=True)
    names=['model_registry.py','model_inputs.py','training_data.py','requirements-training.txt','requirements-data.txt','REVIEW_GUIDE.md',
           'DATA_PREPARATION.md','scripts/download_data.py','scripts/prepare_data.py','scripts/verify_data.py',
           'scripts/prepare_training_data.py','scripts/download_training_models.py','scripts/inspect_hardware.py',
           'scripts/import_reviewed.py','scripts/train_engine.py','scripts/custom_infer.py','scripts/evaluate_reviewed.py',
           'data/review/candidates.jsonl','data/review/review_sheet.csv','data/review/source_splits.json']
    if (ROOT/'data/review/reviewed.jsonl').exists():names.append('data/review/reviewed.jsonl')
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for name in names:z.write(ROOT/name,name)
    print(output)

if __name__=='__main__':main()
