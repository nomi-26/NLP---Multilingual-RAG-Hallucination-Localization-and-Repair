"""Repeatable download of the official SciFact release; raw files stay untouched."""
from pathlib import Path
import hashlib
import json
import tarfile
import requests

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'data/raw/scifact'
URL='https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz'
FILES=('corpus.jsonl','claims_train.jsonl','claims_dev.jsonl','claims_test.jsonl')

def main():
    TARGET.mkdir(parents=True,exist_ok=True)
    archive=TARGET/'data.tar.gz'
    if not archive.exists():
        partial=TARGET/'data.tar.gz.part'
        with requests.get(URL,stream=True,timeout=(20,90)) as response:
            response.raise_for_status()
            with partial.open('wb') as output:
                for block in response.iter_content(1024*1024):
                    if block:output.write(block)
        partial.replace(archive)
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    with tarfile.open(archive,'r:gz') as source:
        for name in FILES:
            if (TARGET/name).exists():continue
            matches=[member for member in source.getmembers() if Path(member.name).name==name and member.isfile()]
            if len(matches)!=1:raise ValueError('Expected exactly one '+name)
            stream=source.extractfile(matches[0])
            if stream is None:raise ValueError('Missing '+name)
            partial=TARGET/(name+'.part')
            with partial.open('wb') as output:
                for block in iter(lambda:stream.read(1024*1024),b''):output.write(block)
            partial.replace(TARGET/name)
    (TARGET/'provenance.json').write_text(json.dumps({'official_url':URL,'archive_sha256':digest,
        'files':{name:{'bytes':(TARGET/name).stat().st_size,'sha256':hashlib.sha256((TARGET/name).read_bytes()).hexdigest()} for name in FILES}},indent=2))
    print('SciFact raw files ready; SHA-256',digest)

if __name__=='__main__':main()
