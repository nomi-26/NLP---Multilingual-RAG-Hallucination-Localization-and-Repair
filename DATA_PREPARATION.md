# Training data preparation

Run from the project folder in PowerShell:

```powershell
.\.venv\Scripts\python.exe .\scripts\prepare_training_data.py
```

This downloads missing files, prepares the data, and verifies saved artifacts.
For entirely offline reproduction add `--offline`. No GPU or new packages are
needed in the current .venv. A fresh environment needs `requirements-data.txt`.
Downloads use fixed official revisions, validate JSON, and rename `.part` files
only when complete. Re-running reuses complete files and safely restarts incomplete
transfers. Existing files at the documented destinations are detected and never
overwritten; files without provenance are marked manual/unverified. Invalid existing
files cause an error instead of silent replacement. SHA256 receipts detect changes.

## Sources and layout

- [RAGTruth](https://github.com/ParticleMedia/RAGTruth), revision
  `c103204b9ce28d6bbad859304bf30de72b8ed8fe`.
  Upstream `dataset/response.jsonl` and `dataset/source_info.jsonl` are saved in
  `data/raw/ragtruth/`, along with the README and license.
- [IndicXNLI](https://huggingface.co/datasets/Divyanshu/indicxnli), revision
  `7092c27872e919f31d0496fb8b9c47bd2cba3f6c`.
  Only `forward/{train,dev,test}/xnli_kn.json` is downloaded under
  `data/raw/indicxnli/kn/`, plus README and official `indicxnli.py` metadata.
  No other language data or backward translations are downloaded.
- Prepared UTF-8 JSONL: `data/prepared/ragtruth_qa/` and
  `data/prepared/indicxnli_kn/`, each with train, validation, test, excluded files.
- Machine-readable counts, revisions, checksums, and audits:
  `data/reports/preparation_report.json`. Full readable records:
  `ragtruth_example.json` and `indicxnli_example.json` in the same folder.

## Preservation and leakage policy

Original row dictionaries are nested under `original`; RAGTruth source records are
joined by `source_id` and preserved under `source`. Responses, evidence, prompts,
labels, quality flags, and annotation metadata are unchanged. Offsets use Python
Unicode character indexing, start-inclusive/end-exclusive. No text normalization
is applied to training text. Every one of 14,289 raw annotated spans matches its
substring; the QA subset contains 2,927 spans. The mismatch report is an empty
`data/reports/ragtruth_span_mismatches.jsonl` (zero mismatches).

RAGTruth sources sharing a normalized evidence passage form connected groups.
Test rows retain official membership and order. Training groups connected to test
are excluded. Approximately 10% of the remaining source groups, sorted by a stable
SHA256 key with seed string `claimcheck-v1:`, become validation. Twelve original
training rows are excluded because their evidence connects to test. No source ID
or normalized individual evidence passage overlaps the prepared splits.

IndicXNLI retains official splits, with priority test > validation > train for
repeated premises. The 135 training rows sharing normalized premises with held-out
data are excluded. Both evaluation splits remain complete. Normalization for
overlap checks only: NFC, casefold, collapsed whitespace. Within-split repeated
premises are retained because NLI deliberately pairs a premise with multiple
hypotheses. Original document IDs are unavailable: this establishes premise-level
isolation, not full original-document provenance or semantic near-duplicate absence.

Excluded rows remain in audit files and raw data; do not train on excluded.jsonl.
Invalid non-test RAGTruth spans would also be excluded; invalid test spans would
be flagged without rewriting the official test. No mismatch occurs in this revision.

## Actual prepared counts

| Dataset | Train | Validation | Test | Excluded |
|---|---:|---:|---:|---:|
| RAGTruth English QA | 4,524 | 498 | 900 | 12 |
| IndicXNLI Kannada | 392,567 | 2,490 | 5,010 | 135 |

Raw QA splits: 5,034 train, 900 test. Raw Kannada splits: 392,702 train,
2,490 validation, 5,010 test. Test rows are preserved in both datasets.

| RAGTruth response annotation status (derived) | Train | Validation | Test |
|---|---:|---:|---:|
| Has annotated span | 1,415 | 145 | 160 |
| No annotated span | 3,109 | 353 | 740 |

| Original RAGTruth span label | Train | Validation | Test |
|---|---:|---:|---:|
| Evident Baseless Info | 1,290 | 114 | 156 |
| Subtle Baseless Info | 760 | 82 | 49 |
| Evident Conflict | 341 | 51 | 30 |
| Subtle Conflict | 42 | 7 | 0 |

The official loader's `ClassLabel(names=...)` metadata is parsed with Python AST
(not executed) and verifies this Kannada mapping:

| Integer | Original NLI label | Train | Validation | Test |
|---:|---|---:|---:|---:|
| 0 | entailment | 130,854 | 830 | 1,670 |
| 1 | neutral | 130,855 | 830 | 1,670 |
| 2 | contradiction | 130,858 | 830 | 1,670 |

## What these labels support

RAGTruth supplies English hallucination spans, four span types, quality metadata,
and flags such as implicit_true and due_to_null. Span presence yields a derived
response-level binary target; it is not a gold three-way NLI label. Preserve the
annotation flags when defining a later training objective.

IndicXNLI supplies Kannada sentence-pair inference labels. Neutral does not
automatically mean hallucination. It supplies no hallucination offsets or repair
targets. Neither dataset supplies gold repaired answers. Kannada localization and
repair supervision still need a separate data design; no model has been trained.

## Verification

`scripts/verify_data.py` independently reads saved artifacts and checks raw/output
checksums, all original fields, joins, span substrings, split isolation, label
mapping, and row conservation including exclusions. Official test membership is
preserved. Preparation also checks that raw files are unchanged before/after.
A complete rerun reused all downloads and reproduced identical SHA256 hashes for
every prepared JSONL file. Independent saved-artifact checks passed on that rerun.

## Readable examples

RAGTruth response 11858 (source 14292) answers a question about butcher-shop
telephone numbers. Its evidence lists shop names, locations and telephone numbers.
The response invents a requirement about a location named bear. The exact annotated
substring at characters [102, 214) is:

> However, none of them are for a specific location named "bear" or have any indication of being related to bears.

Original label: `Evident Baseless Info`. The full response, evidence, annotation
flags and offsets are saved in `data/reports/ragtruth_example.json`.

Kannada training row 2:

- Premise: ನಮ್ಮಲ್ಲಿ ಒಬ್ಬರು ನಿಮ್ಮ ಸೂಚನೆಗಳನ್ನು ಸೂಕ್ಷ್ಮವಾಗಿ ಪಾಲಿಸುತ್ತಾರೆ.
- Hypothesis: ನನ್ನ ತಂಡದ ಸದಸ್ಯರೊಬ್ಬರು ನಿಮ್ಮ ಆದೇಶಗಳನ್ನು ಅತ್ಯಂತ ನಿಖರವಾಗಿ ಕಾರ್ಯಗತಗೊಳಿಸುತ್ತಾರೆ.
- Original label: `0` = `entailment`.

Both statements concern a team member following the recipient's instructions
carefully. Full record: `data/reports/indicxnli_example.json`.
