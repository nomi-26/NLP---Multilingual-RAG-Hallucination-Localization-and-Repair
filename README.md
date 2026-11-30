# ClaimCheck

Local document Q&A with BGE-M3 retrieval, persistent ChromaDB, SQLite, Qwen3-4B
GGUF generation, and experimental XLM-R verifier/localizer plus mT5 repair.
Windows CPU application; no Docker, Node.js, paid API or GPU required to run.

## Fresh clone and run on Windows

Install Python 3.14 from [python.org](https://www.python.org/downloads/windows/) if
needed. The tested local version is 3.14.6. In PowerShell:

```powershell
git clone https://github.com/nomi-26/NLP---Multilingual-RAG-Hallucination-Localization-and-Repair.git
cd NLP---Multilingual-RAG-Hallucination-Localization-and-Repair
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

`setup.ps1` creates `.venv`, installs packages, verifies/downloads the three
custom checkpoints from the `models-v1` GitHub Release, downloads pinned BGE-M3
and Qwen GGUF weights, installs the CPU generator runtime, and starts the app.
The downloads are several gigabytes and can take time. Rerunning setup skips
valid custom files and reuses cached downloads. Open http://127.0.0.1:8000/.
Upload a searchable PDF or UTF-8 TXT and wait for indexing to finish.

If you already have the three `claimcheck-{verifier,localizer,repair}.zip` assets,
put them in one folder and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -ModelAssets 'C:\path\to\model-assets'
```

For later starts, use `.\.venv\Scripts\python.exe scripts/start_local_app.py`.
Configuration is in `.env.example`; no API key is required for local use.
Never commit `.env`.

## Custom checkpoints and actual limitations

The installed custom verifier, localizer, and repair checkpoints were fully
trained in Colab and are available for **experimental** use. They are not
independently evaluated. A direct diagnostic misclassified a supported claim as
insufficient, so do not present the pipeline as accurate or production ready.
The original draft and model decisions remain inspectable. Training instructions
are in `TRAINING_GUIDE.md`; the reviewed source records needed to reproduce
training are tracked under `data/review/`.

## Interface behavior

- With all three custom checkpoints installed, questions run local Qwen generation,
  XLM-R verification and span localization, and mT5 correction proposals.
  Corrections are accepted only after verifier rechecking. The original draft,
  source citations and model decisions remain available for inspection.

- Answer progress counts completed stages: retrieval, drafting, verification,
  localization, repair/rechecking. It is not an elapsed-time percentage.
- Original Answer highlights exact model-localized spans. After Repair highlights
  accepted replacements or a clearly labeled abstention for explicit source
  conflicts. Unresolved claims are not silently declared correct.
- For a two-number question with an explicit unresolved source conflict, if the
  draft selects one number and the verifier marks it insufficient, the app shows
  the original choice in red and a cited "cannot determine" response in green.
  This is an evidence-grounded abstention, not an mT5 verified number repair.
  When no replacement is accepted, the app does not show a duplicate repair tab.
- No injected errors or scripted repair demonstrations are part of the live UI.
- Chats are session-only; page close/reload ends the page session, with heartbeat
  expiry as fallback. Uploaded documents and their indexes remain local.
- Kannada/Hindi output budget defaults to 768 tokens; tokens are not words.
  Longer output can still be incomplete or inaccurate and takes longer on CPU.

## Development

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe tests/test_rag.py
.\.venv\Scripts\python.exe tests/test_training_data.py
.\.venv\Scripts\python.exe scripts/test_repair_ui.py
```

Browser tests use installed Microsoft Edge and explicit response fixtures.
Live inference diagnostics are recorded separately. See LIVE_RAG.md,
DATA_PREPARATION.md, REVIEW_GUIDE.md and TRAINING_GUIDE.md.

## GitHub handoff

Commit code, documentation, tests, dependency files, notebooks,
`model-release.json`, and the allowlisted `data/review/` source records.
`.gitignore` continues to exclude virtual environments, model weights, raw
downloads, uploads, SQLite/Chroma databases, logs, caches and secrets. The
checked-in review records are small; uploaded documents and chat history are not
part of the repo. Do not force-add excluded paths.

### Publish model assets once

The three model ZIPs are generated locally by:

```powershell
.\.venv\Scripts\python.exe scripts/package_model_release.py
```

They appear in `data/exports/model-release/`; the command writes their SHA-256
hashes to `model-release.json`. On the GitHub repository, open **Releases → Draft a
new release**, create tag **`models-v1`**, attach exactly the three generated
`claimcheck-verifier.zip`, `claimcheck-localizer.zip`, and `claimcheck-repair.zip`
files, then publish. Commit and push `model-release.json` with the code. The
release assets are required for `setup.ps1` on a fresh clone; until they are
published, use the `-ModelAssets` option with the local archives. GitHub regular
Git rejects files above 100 MiB, so do not add model ZIPs or weights to Git.

The combined `data/exports/claimcheck-models.zip` was replaced locally and now
contains a nonempty verifier weight. Its roughly 2.4 GB size exceeds GitHub's
2 GiB limit for one release asset, so publish the three task ZIPs instead.

### What a clone needs

| Folder | In Git? | Needed to run? | How it is restored |
| --- | --- | --- | --- |
| `data/review/` source records | Yes | No, only for training/reproducibility | Comes with clone |
| `data/models/custom/` | No | Yes, for custom verification and repair | `setup.ps1` downloads the three Release assets |
| `data/models/bge-m3/`, Qwen GGUF, `data/tools/` | No | Yes | `setup.ps1` downloads pinned upstream files |
| `data/raw/`, `data/prepared/`, `data/exports/` | No | No, only for data work and packaging | Rebuild with scripts when needed |
| `data/uploads/`, SQLite, Chroma | No | Created as documents are uploaded | App recreates them locally |

Without the model Release assets, a clone cannot run the full custom pipeline.
If the repository is private and automatic Release downloads fail, download the
three assets in your browser and use `setup.ps1 -ModelAssets`.

Run `scripts/package_source.py` with the project Python to create
`data/exports/claimcheck-source.zip`: a source/review handoff with a SHA-256 manifest.
Do not delete local model/data folders just to make a small Git repository.
