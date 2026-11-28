"""Independent saved-artifact checks, including original content and split conservation."""
from collections import Counter
import json
from prepare_data import OUT, RAW, REPORT, SPLITS, read_rows, fingerprint, passage_keys, overlap_report
from download_data import ROOT, sha256


def main():
    report = json.loads((REPORT / 'preparation_report.json').read_text(encoding='utf-8'))
    for name, expected in (report['raw_sha256'] | report['prepared_sha256']).items():
        assert sha256(ROOT / name) == expected, name
    sources = {r['source_id']: r for r in read_rows(RAW / 'ragtruth/source_info.jsonl')}
    raw = {r['id']: r for r in read_rows(RAW / 'ragtruth/response.jsonl') if sources[r['source_id']]['task_type'] == 'QA'}
    all_ids, source_sets, evidence_sets = [], {}, {}
    for split in (*SPLITS, 'excluded'):
        rows = read_rows(OUT / 'ragtruth_qa' / f'{split}.jsonl')
        if split != 'excluded':
            source_sets[split] = {r['original']['source_id'] for r in rows}
            evidence_sets[split] = set().union(*(passage_keys(r['source']) for r in rows))
        for record in rows:
            original = record['original']
            assert original == raw[original['id']]
            assert record['source'] == sources[original['source_id']]
            all_ids.append(original['id'])
            for label in original['labels']:
                assert original['response'][label['start']:label['end']] == label['text']
        if split == 'test':
            assert {r['original']['id'] for r in rows} == {i for i, r in raw.items() if r['split'] == 'test'}
    assert Counter(all_ids) == Counter(raw.keys())
    overlap_report(source_sets)
    overlap_report(evidence_sets)
    print('PASS RAGTruth: all originals, joins, offsets, test membership, conservation, source/passage isolation')
    excluded = read_rows(OUT / 'indicxnli_kn/excluded.jsonl')
    premise_sets = {}
    for split, directory in [('train', 'train'), ('validation', 'dev'), ('test', 'test')]:
        data = json.loads((RAW / f'indicxnli/kn/forward/{directory}/xnli_kn.json').read_text(encoding='utf-8'))[split]
        indices, keys = [], set()
        with (OUT / 'indicxnli_kn' / f'{split}.jsonl').open(encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                assert r['original'] == data[r['row_index']]
                assert r['official_split'] == r['prepared_split'] == split
                assert r['label_name'] == report['indicxnli']['label_mapping'][str(r['original']['label'])]
                indices.append(r['row_index'])
                keys.add(fingerprint(r['original']['premise']))
        for r in excluded:
            if r['official_split'] == split:
                assert r['original'] == data[r['row_index']]
                indices.append(r['row_index'])
        assert sorted(indices) == list(range(len(data)))
        premise_sets[split] = keys
        print('PASS IndicXNLI', split, ': originals, labels, row conservation')
    overlap_report(premise_sets)
    print('PASS raw/output checksums and zero cross-split normalized-premise overlap')


if __name__ == '__main__':
    main()
