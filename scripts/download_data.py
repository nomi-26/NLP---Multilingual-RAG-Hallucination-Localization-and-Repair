"""Fetch pinned official data, preserving existing files; atomic, repeatable downloads."""
from pathlib import Path
import hashlib
import json
import time
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
RAG_REV = 'c103204b9ce28d6bbad859304bf30de72b8ed8fe'
INDIC_REV = '7092c27872e919f31d0496fb8b9c47bd2cba3f6c'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def validate(path, kind):
    if kind == 'jsonl':
        with path.open(encoding='utf-8') as f:
            count = sum(1 for line in f if json.loads(line))
        assert count > 0
    elif kind == 'json':
        with path.open(encoding='utf-8') as f:
            assert json.load(f)
    else:
        assert path.stat().st_size > 0


def download(relative, urls, revision, kind):
    path = RAW / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = path.with_name(path.name + '.provenance.json')
    if path.exists():
        validate(path, kind)
        digest = sha256(path)
        if receipt.exists():
            previous = json.loads(receipt.read_text(encoding='utf-8'))
            if previous['sha256'] != digest:
                raise ValueError(f'Raw file changed; refusing to overwrite: {path}')
        else:
            receipt.write_text(json.dumps({'sha256': digest, 'bytes': path.stat().st_size,
                'origin': 'existing/manual; revision not independently verified',
                'expected_revision': revision, 'official_urls': urls}, indent=2), encoding='utf-8')
        print('REUSE', relative, flush=True)
        return
    errors = []
    temporary = path.with_name(path.name + '.part')
    for url in urls:
        for attempt in range(2):
            try:
                print('DOWNLOAD', relative, 'attempt', attempt + 1, flush=True)
                # Restart partial transfers safely rather than append unchecked bytes.
                with requests.get(url, stream=True, timeout=(20, 90)) as response:
                    response.raise_for_status()
                    with temporary.open('wb') as f:
                        for block in response.iter_content(1024 * 1024):
                            f.write(block)
                validate(temporary, kind)
                temporary.replace(path)
                receipt.write_text(json.dumps({'sha256': sha256(path),
                    'bytes': path.stat().st_size, 'revision': revision,
                    'url': url, 'origin': 'official pinned download'}, indent=2), encoding='utf-8')
                print('SAVED', relative, path.stat().st_size, 'bytes', flush=True)
                return
            except (requests.RequestException, ValueError, AssertionError) as exc:
                errors.append(str(exc))
                print('RETRY', str(exc)[:250], flush=True)
                time.sleep(1)
    raise RuntimeError(f'Both official routes failed. Save {urls[0]} to {path}, then rerun. Errors: {errors}')


def main():
    for filename in ('README.md', 'LICENSE', 'response.jsonl', 'source_info.jsonl'):
        remote = 'dataset/' + filename if filename.endswith('.jsonl') else filename
        download('ragtruth/' + filename, [
            f'https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{RAG_REV}/{remote}',
            f'https://github.com/ParticleMedia/RAGTruth/raw/{RAG_REV}/{remote}',
        ], RAG_REV, 'jsonl' if filename.endswith('.jsonl') else 'text')
    for filename in ('README.md', 'indicxnli.py', 'forward/dev/xnli_kn.json',
                     'forward/test/xnli_kn.json', 'forward/train/xnli_kn.json'):
        url = f'https://huggingface.co/datasets/Divyanshu/indicxnli/resolve/{INDIC_REV}/{filename}'
        download('indicxnli/kn/' + filename, [url, url + '?download=true'],
                 INDIC_REV, 'json' if filename.endswith('.json') else 'text')


if __name__ == '__main__':
    main()
