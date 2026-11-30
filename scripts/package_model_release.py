"""Create three GitHub Release assets from the installed custom checkpoints.

Each asset stays below GitHub's 2 GiB per-release-asset limit. Never put model
weights in ordinary Git. The generated manifest is committed with the source.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / 'data/models/custom'
OUTPUT = ROOT / 'data/exports/model-release'
MANIFEST = ROOT / 'model-release.json'
TASKS = ('verifier', 'localizer', 'repair')
RELEASE_URL = ('https://github.com/nomi-26/'
               'NLP---Multilingual-RAG-Hallucination-Localization-and-Repair/'
               'releases/download/models-v1')
MAX_ASSET_BYTES = 2 * 1024**3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    archives = []
    for task in TASKS:
        folder = MODEL_ROOT / task
        weight = folder / 'model.safetensors'
        if not weight.is_file() or weight.stat().st_size < 100_000_000:
            raise SystemExit(f'{task}: trained model.safetensors is missing or empty')
        for required in ('config.json', 'training_manifest.json', 'tokenizer_config.json'):
            if not (folder / required).is_file():
                raise SystemExit(f'{task}: {required} is missing')
        files = sorted(p for p in folder.rglob('*') if p.is_file())
        archive_path = OUTPUT / f'claimcheck-{task}.zip'
        temporary = archive_path.with_suffix('.zip.part')
        entries = []
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED,
                             allowZip64=True) as archive:
            for path in files:
                name = (Path('custom') / task / path.relative_to(folder)).as_posix()
                archive.write(path, name)
                entries.append({'path': name, 'bytes': path.stat().st_size,
                                'sha256': sha256(path)})
        if temporary.stat().st_size >= MAX_ASSET_BYTES:
            temporary.unlink()
            raise SystemExit(f'{task}: asset exceeds GitHub Release 2 GiB limit')
        temporary.replace(archive_path)
        archives.append({'task': task, 'name': archive_path.name,
                         'bytes': archive_path.stat().st_size,
                         'sha256': sha256(archive_path), 'files': entries})
        print(f'{task}: {archive_path.name} ({archive_path.stat().st_size:,} bytes)', flush=True)
    data = {'format': 1, 'release_url': RELEASE_URL, 'archives': archives}
    MANIFEST.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print('Manifest:', MANIFEST)


if __name__ == '__main__':
    main()
