"""Verify and restore custom models from local ZIPs or checked Git LFS parts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import requests

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / 'data/models'
MANIFEST = ROOT / 'model-release.json'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, archive: Path, expected: str) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_suffix(archive.suffix + '.part')
    resume = partial.stat().st_size if partial.exists() else 0
    headers = {'Range': f'bytes={resume}-'} if resume else {}
    with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        mode = 'ab' if resume and response.status_code == 206 else 'wb'
        with partial.open(mode) as stream:
            for block in response.iter_content(8 * 1024 * 1024):
                if block:
                    stream.write(block)
    if sha256(partial) != expected:
        raise ValueError(f'Download incomplete or SHA-256 mismatch: {archive.name}. Rerun to retry.')
    partial.replace(archive)


def target_for(name: str) -> Path:
    relative = Path(name)
    target = (MODEL_ROOT / relative).resolve()
    if relative.is_absolute() or not target.is_relative_to(MODEL_ROOT.resolve()):
        raise ValueError(f'Unsafe archive path: {name}')
    return target


def installed_valid(spec: dict) -> bool:
    return all((target := target_for(item['path'])).is_file()
               and target.stat().st_size == item['bytes']
               and sha256(target) == item['sha256']
               for item in spec['files'])


def assemble_archive(spec: dict, asset_dir: Path) -> Path:
    """Reassemble a ZIP from small LFS parts, checking every part and the ZIP."""
    parts = spec.get('parts') or []
    if not parts:
        raise FileNotFoundError(f'No LFS parts listed for {spec["name"]}')
    archive = asset_dir / spec['name']
    temporary = archive.with_suffix('.zip.assembling')
    digest = hashlib.sha256()
    total = 0
    try:
        with temporary.open('wb') as output:
            for part in parts:
                name = part['name']
                if Path(name).name != name or name in ('.', '..'):
                    raise ValueError(f'Unsafe LFS part name: {name}')
                path = asset_dir / 'parts' / name
                if not path.is_file() or path.stat().st_size != part['bytes'] or sha256(path) != part['sha256']:
                    raise ValueError(f'Missing or corrupt LFS part: {path}. Run git lfs pull and retry.')
                with path.open('rb') as source:
                    for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
                        output.write(block)
                        digest.update(block)
                        total += len(block)
        if total != spec['bytes'] or digest.hexdigest() != spec['sha256']:
            raise ValueError(f'Assembled ZIP does not match manifest: {archive}')
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    return archive


def restore_one(spec: dict, archive: Path) -> None:
    if sha256(archive) != spec['sha256']:
        raise ValueError(f'Archive SHA-256 mismatch: {archive}')
    expected = {item['path']: item for item in spec['files']}
    with zipfile.ZipFile(archive) as bundle:
        if set(bundle.namelist()) != set(expected):
            raise ValueError(f'Unexpected files in {archive.name}')
        for name, item in expected.items():
            target = target_for(name)
            if target.exists() and target.stat().st_size == item['bytes'] and sha256(target) == item['sha256']:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary_name = tempfile.mkstemp(prefix='.restore-', dir=target.parent)
            temporary = Path(temporary_name)
            try:
                with os.fdopen(fd, 'wb') as output, bundle.open(name) as source:
                    shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
                if temporary.stat().st_size != item['bytes'] or sha256(temporary) != item['sha256']:
                    raise ValueError(f'Corrupt model file: {name}')
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
    print(f"Restored {spec['task']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset-dir', type=Path, default=ROOT / 'data/exports/model-release')
    parser.add_argument('--release-url', help='Optional alternate download URL for model assets')
    parser.add_argument('--offline', action='store_true', help='Use only archives already in asset-dir')
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    base_url = (args.release_url or manifest.get('release_url') or '').rstrip('/')
    for spec in manifest['archives']:
        if installed_valid(spec):
            print(f"Verified installed {spec['task']}; download skipped", flush=True)
            continue
        archive = args.asset_dir / spec['name']
        assembled = False
        if not archive.exists() or sha256(archive) != spec['sha256']:
            if spec.get('parts') and args.asset_dir.resolve() == (ROOT / 'data/exports/model-release').resolve():
                archive = assemble_archive(spec, args.asset_dir)
                assembled = True
            elif args.offline:
                raise SystemExit(f'Missing valid model ZIP: {archive}. Run git lfs pull or use setup.ps1 -ModelAssets.')
            elif base_url:
                print(f'Downloading {spec["name"]} from {base_url}', flush=True)
                try:
                    fetch(f'{base_url}/{spec["name"]}', archive, spec['sha256'])
                except requests.RequestException as exc:
                    raise SystemExit(f'Could not download {spec["name"]}: {exc}') from exc
            else:
                raise SystemExit(f'Missing valid model ZIP: {archive}. Run git lfs pull or give --release-url.')
        try:
            restore_one(spec, archive)
        finally:
            if assembled:
                archive.unlink(missing_ok=True)
    print('Custom model files verified and ready.')


if __name__ == '__main__':
    main()
