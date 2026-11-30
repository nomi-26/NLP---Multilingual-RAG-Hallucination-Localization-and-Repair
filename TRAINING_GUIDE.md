# ClaimCheck training: current procedure

## Actual status

All installed custom models are experimental CPU pilots, not reliable final models.
The verifier/localizer diagnostic failed. The newer repair-v2 candidate completed
153 decoder-training updates (51 reviewed rows, three epochs, 460 seconds), but
failed all three authored diagnostic cases. It is NOT installed.
Training loss fell 19.68 -> 8.10 -> 4.72 across epochs; this is not validation accuracy.
Reports: data/reports/repair_v2_training_summary.json and repair_v2_diagnostic.json.

The revised recipe fixes claim truncation, shuffles epochs deterministically,
weights classification losses, selects checkpoints by validation loss, and supports
resume and early stopping. Full training uses all model layers on a free GPU.
The notebook has been syntax-checked locally, not executed in Colab.

## 1. Finish validation review

The CSV currently has 51 accepted training cases. Its 20 validation and 20 test
cases remain unreviewed. Follow REVIEW_GUIDE.md. Reviewer IDs are optional.
Review validation rows before choosing checkpoints. Test rows must be reviewed
independently and must not be used to tune settings. Do not simply accept all rows.

In this project's VS Code PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe scripts/import_reviewed.py
.\.venv\Scripts\python.exe scripts/package_colab.py
```

Success: imported counts include reviewed validation rows, and the upload bundle
is regenerated at data/exports/claimcheck-colab.zip. Test review is required for
final evaluation/export, not for starting training.

## 2. Open free Colab

1. Open https://colab.research.google.com/ and sign in.
2. File > Upload notebook > choose notebooks/ClaimCheck_Training.ipynb.
3. Runtime > Change runtime type > T4 GPU > Save. Use free compute only. If no
   free GPU is offered, retry later; do not purchase compute units.
4. Run cells in order. In the upload cell choose data/exports/claimcheck-colab.zip.
5. Authorize the Drive mount so checkpoints survive runtime disconnections.
6. Run the hardware and smoke checks before starting full jobs.

The package excludes .env, API keys, uploaded PDFs, and large model weights.
Public data and base model weights download in Colab using pinned revisions.

## 3. Train and resume

The notebook runs the same scripts as Windows, using full-model Adafactor and
activation checkpointing, sequence length 512, with these maximum schedules:

| Stage | Epochs | Batch | Learning rate |
|---|---:|---:|---:|
| Kannada NLI verifier | 1 bounded 12,000-row subset (1,500 updates) | 8 | 2e-5 |
| Reviewed claim adaptation | 10 | 4 | 2e-5 |
| English/Kannada localizer | 3 | 4 | 2e-5 |
| Reviewed repair pairs | 15 | 2 | 3e-4 |

The full Kannada NLI train file contains 392,567 rows and would require about
49,071 updates at batch size 8. The notebook deliberately uses 12,000 rows on a
free T4 and prints progress every 25 updates. If the earlier unbounded run saved
a complete checkpoint in Drive, the bounded run initializes from its model
weights with a fresh optimizer. These are starting settings, not a claim of optimal accuracy. Validation-loss
selection and patience 3 prevent automatically choosing the last epoch. Data is
source-separated; official test sets remain untouched. Test labels never select
checkpoints. If memory fails, restart that task with batch 1 in a NEW output folder.

Checkpoints are under MyDrive/ClaimCheck/checkpoints-v2. Rerun setup cells after a
disconnect, then rerun the training cell to resume. Model, optimizer, RNG state,
and batch position are saved. The input revision and data fingerprint must match.
Do not resume older v1 checkpoints with the new input recipe.

## 4. Evaluate and export

1. Complete independent test reviews before the evaluation cell. If reviews were
   updated locally, re-import/package and replace the review files in Colab.
2. Run the evaluation cell on the selected best checkpoints. It reports actual
   held-out verifier F1, span F1, and repair exact match. A 20-case pilot is small;
   inspect errors rather than treating successful execution as quality evidence.
3. Download claimcheck-models.zip from the export cell (also saved in Drive).
4. Extract into this project's data/models so these folders exist:
   data/models/custom/verifier, data/models/custom/localizer, data/models/custom/repair.
5. Restart with .\.venv\Scripts\python.exe scripts/start_local_app.py.

No final quality result is currently available. More diverse reviewed examples
will be needed if held-out evaluation remains poor.
