"""Package custom checkpoints as small Git LFS parts with a checked manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / 'data/models/custom'
OUTPUT = ROOT / 'data/exports/model-release'
MANIFEST = ROOT / 'model-release.json'
TASKS = ('verifier', 'localizer', 'repair')
MAX_ASSET_BYTES = 2 * 1024**3
PART_BYTES = 100 * 1024**2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def split_archive(archive_path: Path, part_bytes: int = PART_BYTES) -> list[dict]:
    if part_bytes <= 0:
        raise ValueError('part_bytes must be positive')
    parts_dir = archive_path.parent / 'parts'
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    with archive_path.open('rb') as source:
        index = 0
        while True:
            block = source.read(part_bytes)
            if not block:
                break
            name = f'{archive_path.name}.{index:03d}.part'
            path = parts_dir / name
            if not path.exists() or path.stat().st_size != len(block) or sha256(path) != hashlib.sha256(block).hexdigest():
                temporary = path.with_suffix('.writing')
                temporary.write_bytes(block)
                temporary.replace(path)
            parts.append({'name': name, 'bytes': len(block),
                          'sha256': hashlib.sha256(block).hexdigest()})
            print(f'  {name} ({len(block):,} bytes)', flush=True)
            index += 1
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-existing', action='store_true',
                        help='Split the verified ZIPs in the existing manifest without rebuilding them')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.split_existing:
        data = json.loads(MANIFEST.read_text(encoding='utf-8'))
        archives = data['archives']
    else:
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
            with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED,
                                 compresslevel=6, allowZip64=True) as archive:
                for path in files:
                    name = (Path('custom') / task / path.relative_to(folder)).as_posix()
                    archive.write(path, name)
                    entries.append({'path': name, 'bytes': path.stat().st_size,
                                    'sha256': sha256(path)})
            if temporary.stat().st_size >= MAX_ASSET_BYTES:
                temporary.unlink()
                raise SystemExit(f'{task}: archive exceeds GitHub Free LFS 2 GiB file limit')
            temporary.replace(archive_path)
            archives.append({'task': task, 'name': archive_path.name,
                             'bytes': archive_path.stat().st_size,
                             'sha256': sha256(archive_path), 'files': entries})
            print(f'{task}: {archive_path.name} ({archive_path.stat().st_size:,} bytes)', flush=True)
    for spec in archives:
        archive_path = OUTPUT / spec['name']
        if archive_path.stat().st_size != spec['bytes'] or sha256(archive_path) != spec['sha256']:
            raise SystemExit(f'Archive does not match manifest: {archive_path}')
        spec['parts'] = split_archive(archive_path)
    data = {'format': 2, 'distribution': 'git-lfs-parts', 'part_bytes': PART_BYTES,
            'archives': archives}
    MANIFEST.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print('Manifest:', MANIFEST)


if __name__ == '__main__':
    main()
