"""Offline preparation. Preserve originals; audit offsets and isolate shared sources."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import ast
import hashlib
import json
import re
import unicodedata

from download_data import RAW, ROOT, sha256, RAG_REV, INDIC_REV

OUT = ROOT / 'data' / 'prepared'
REPORT = ROOT / 'data' / 'reports'
SPLITS = ('train', 'validation', 'test')


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    temp.replace(path)


def read_rows(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def fingerprint(text):
    # Normalization is ONLY for leakage detection; original text never changes.
    text = ' '.join(unicodedata.normalize('NFC', text).casefold().split())
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def passage_keys(source):
    evidence = source['source_info']['passages']
    passages = re.split(r'(?:^|\n\s*\n)passage\s+\d+\s*:', evidence, flags=re.I)
    return {fingerprint(x) for x in passages if x.strip()}


def overlap_report(sets):
    result = {f'{a}__{b}': len(sets[a] & sets[b]) for a, b in combinations(SPLITS, 2)}
    assert not any(result.values()), result
    return result


def prepare_rag():
    sources_list = read_rows(RAW / 'ragtruth/source_info.jsonl')
    sources = {x['source_id']: x for x in sources_list}
    assert len(sources) == len(sources_list), 'Duplicate source IDs'
    responses = read_rows(RAW / 'ragtruth/response.jsonl')
    assert len({r['id'] for r in responses}) == len(responses), 'Duplicate response IDs'
    mismatches, checked, bad_ids = [], 0, set()
    for row in responses:
        assert row['source_id'] in sources, 'Missing source join'
        assert row['split'] in ('train', 'test')
        for i, span in enumerate(row['labels']):
            checked += 1
            start, end = span['start'], span['end']
            actual = row['response'][start:end]
            if not (0 <= start < end <= len(row['response'])) or actual != span['text']:
                bad_ids.add(row['id'])
                mismatches.append({'response_id': row['id'], 'source_id': row['source_id'],
                    'span_index': i, 'annotation': span, 'actual_substring': actual})
    write_rows(REPORT / 'ragtruth_span_mismatches.jsonl', mismatches)
    qa = {k: s for k, s in sources.items() if s['task_type'] == 'QA'}
    rows = [r for r in responses if r['source_id'] in qa]
    keys = {sid: passage_keys(source) for sid, source in qa.items()}
    assert all(keys.values()), 'Missing QA evidence'
    # Connected components keep sources sharing even one evidence passage together.
    parent = {sid: sid for sid in qa}

    def find(sid):
        while parent[sid] != sid:
            parent[sid] = parent[parent[sid]]
            sid = parent[sid]
        return sid

    seen = {}
    for sid in sorted(qa):
        for key in sorted(keys[sid]):
            if key in seen:
                a, b = find(sid), find(seen[key])
                parent[max(a, b)] = min(a, b)
            else:
                seen[key] = sid
    groups = {sid: find(sid) for sid in qa}
    test_groups = {groups[r['source_id']] for r in rows if r['split'] == 'test'}
    available = sorted({groups[r['source_id']] for r in rows if r['split'] == 'train'} - test_groups,
                       key=lambda x: fingerprint('claimcheck-v1:' + x))
    validation_groups = set(available[:max(1, round(len(available) * .1))])
    prepared = {s: [] for s in SPLITS}
    excluded = []
    for row in rows:
        sid = row['source_id']
        split = row['split']
        reason = None
        if split == 'train':
            if groups[sid] in test_groups:
                reason = 'source_or_evidence_connected_to_official_test'
            elif row['id'] in bad_ids:
                reason = 'invalid_span_offsets'
            elif groups[sid] in validation_groups:
                split = 'validation'
        record = {'dataset': 'ragtruth', 'language': 'en', 'prepared_split': split,
                  'original': row, 'source': qa[sid], 'source_group': groups[sid],
                  'span_offsets_valid': row['id'] not in bad_ids,
                  'has_annotated_hallucination': bool(row['labels'])}
        if reason:
            excluded.append(dict(record, exclusion_reason=reason))
        else:
            prepared[split].append(record)
    assert [r['original'] for r in prepared['test']] == [r for r in rows if r['split'] == 'test']
    report = {'raw_response_rows': len(responses), 'raw_source_rows': len(sources),
              'qa_rows': len(rows), 'qa_sources': len(qa),
              'official_qa_splits': dict(Counter(r['split'] for r in rows)),
              'all_tasks_spans_checked': checked, 'all_tasks_span_mismatches': len(mismatches),
              'qa_spans_checked': sum(len(r['labels']) for r in rows),
              'excluded_rows': len(excluded),
              'exclusion_reasons': dict(Counter(r['exclusion_reason'] for r in excluded)),
              'official_test_preserved': True, 'splits': {}}
    source_sets, evidence_sets = {}, {}
    for split, items in prepared.items():
        write_rows(OUT / 'ragtruth_qa' / f'{split}.jsonl', items)
        source_sets[split] = {r['original']['source_id'] for r in items}
        evidence_sets[split] = set().union(*(keys[sid] for sid in source_sets[split]))
        report['splits'][split] = {'rows': len(items), 'sources': len(source_sets[split]),
            'response_labels': dict(Counter('has_annotated_span' if r['original']['labels'] else
                'no_annotated_span' for r in items)),
            'span_labels': dict(Counter(span['label_type'] for r in items for span in r['original']['labels']))}
    report['source_overlap'] = overlap_report(source_sets)
    report['evidence_passage_overlap'] = overlap_report(evidence_sets)
    write_rows(OUT / 'ragtruth_qa/excluded.jsonl', excluded)
    example = min((r for r in prepared['train'] if r['original']['labels']),
                  key=lambda r: len(r['original']['response']) + len(r['source']['source_info']['passages']))
    dump(REPORT / 'ragtruth_example.json', example)
    return report


def label_mapping():
    # Inspect official metadata without executing downloaded Python code.
    tree = ast.parse((RAW / 'indicxnli/kn/indicxnli.py').read_text(encoding='utf-8'))
    mappings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'ClassLabel':
            mappings.extend(ast.literal_eval(k.value) for k in node.keywords if k.arg == 'names')
    assert len(mappings) == 1
    assert set(mappings[0]) == {'entailment', 'contradiction', 'neutral'}
    return dict(enumerate(mappings[0]))


def prepare_indic():
    mapping = label_mapping()
    report = {'config': 'kn', 'label_mapping': mapping, 'official_splits': {}, 'splits': {},
              'leakage_scope': 'NFC/casefold/whitespace-normalized premise. Original document IDs are not supplied.'}
    keys_by_split, reserved = {}, set()
    excluded = []
    example = None
    for split, directory in [('test', 'test'), ('validation', 'dev'), ('train', 'train')]:
        path = RAW / f'indicxnli/kn/forward/{directory}/xnli_kn.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        assert list(data) == [split], f'Unexpected source keys: {list(data)}'
        rows = data[split]
        report['official_splits'][split] = {'rows': len(rows),
            'labels': dict(Counter(mapping[r['label']] for r in rows))}
        counts, retained_keys, kept = Counter(), set(), 0
        target = OUT / 'indicxnli_kn' / f'{split}.jsonl'
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix('.tmp')
        with temp.open('w', encoding='utf-8', newline='\n') as f:
            for i, row in enumerate(rows):
                assert type(row['label']) is int and row['label'] in mapping
                assert isinstance(row['premise'], str) and row['premise'].strip()
                assert isinstance(row['hypothesis'], str) and row['hypothesis'].strip()
                key = fingerprint(row['premise'])
                record = {'dataset': 'indicxnli', 'language': 'kn', 'official_split': split,
                          'prepared_split': split, 'row_index': i, 'original': row,
                          'label_name': mapping[row['label']], 'premise_group': key}
                if key in reserved:
                    excluded.append(dict(record, exclusion_reason='premise_in_higher_priority_split'))
                    continue
                retained_keys.add(key)
                counts[mapping[row['label']]] += 1
                kept += 1
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
                if (split == 'train' and example is None and row['label'] == 0
                    and 25 < len(row['premise']) < 85 and 25 < len(row['hypothesis']) < 85
                    and row['premise'] != row['hypothesis']):
                    example = record
        temp.replace(target)
        keys_by_split[split] = retained_keys
        reserved |= retained_keys
        report['splits'][split] = {'rows': kept, 'labels': dict(counts), 'unique_premises': len(retained_keys)}
        if split == 'test':
            assert kept == len(rows)
        del rows, data
    report['premise_overlap'] = overlap_report(keys_by_split)
    report['excluded_rows'] = len(excluded)
    report['excluded_by_official_split'] = dict(Counter(r['official_split'] for r in excluded))
    report['official_test_preserved'] = True
    write_rows(OUT / 'indicxnli_kn/excluded.jsonl', excluded)
    dump(REPORT / 'indicxnli_example.json', example)
    return report


def main():
    raw_files = sorted(p for p in RAW.rglob('*') if p.is_file() and not p.name.endswith('.part'))
    before = {str(p.relative_to(ROOT)): sha256(p) for p in raw_files}
    for receipt in RAW.rglob('*.provenance.json'):
        metadata = json.loads(receipt.read_text(encoding='utf-8'))
        original = receipt.with_name(receipt.name.removesuffix('.provenance.json'))
        assert sha256(original) == metadata['sha256'], f'Raw checksum failed: {original}'
    print('Preparing RAGTruth...', flush=True)
    rag = prepare_rag()
    print('Preparing Kannada IndicXNLI...', flush=True)
    indic = prepare_indic()
    assert all(sha256(ROOT / name) == digest for name, digest in before.items()), 'Raw files changed'
    report = {'ragtruth_revision': RAG_REV, 'indicxnli_revision': INDIC_REV,
              'raw_sha256': before, 'ragtruth': rag, 'indicxnli': indic,
              'labels_available': {
                  'ragtruth': 'Original hallucination span types, offsets, annotation metadata and quality. Response binary flag is derived from span presence. No gold repaired answers.',
                  'indicxnli': 'Sentence-pair NLI labels only. No hallucination spans, repair targets, or original document IDs.'}}
    report['prepared_sha256'] = {str(p.relative_to(ROOT)): sha256(p) for p in sorted(OUT.rglob('*.jsonl'))}
    report['script_sha256'] = {str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT / 'scripts').glob('*.py'))}
    dump(REPORT / 'preparation_report.json', report)
    print(json.dumps({'ragtruth': rag, 'indicxnli': indic}, indent=2))


if __name__ == '__main__':
    main()
