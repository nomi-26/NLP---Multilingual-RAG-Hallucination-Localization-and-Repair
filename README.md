# ClaimCheck

Local document Q&A with BGE-M3 retrieval, persistent ChromaDB, SQLite, Qwen3-4B
GGUF generation, and experimental XLM-R verifier/localizer plus mT5 repair.
Windows CPU application; no Docker, Node.js, paid API or GPU required to run.

## Team setup (PowerShell in the repository folder)

Install Python 3.14 from python.org if needed. The tested local version is 3.14.6.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_embedding_model.py
.\.venv\Scripts\python.exe scripts/download_quantized_generator.py
.\.venv\Scripts\python.exe scripts/start_local_app.py
```

Open http://127.0.0.1:8000/. Upload a searchable PDF or UTF-8 TXT and wait for
indexing to finish. Configuration is documented in `.env.example`; API keys are
not required for the local default. Never commit `.env`.

## Custom checkpoints and actual limitations

Custom-only answering also needs `data/models/custom/verifier`, `localizer`, and
`repair`, including their weights, tokenizers, configs and manifests. Transfer
these folders separately from the project owner; large weights are intentionally
excluded from Git. Alternatively reproduce training via TRAINING_GUIDE.md and
the free Colab notebook. Public datasets/base-model downloads are pinned.
Reviewed data is included in the separate Colab bundle, not in this source ZIP.

The available checkpoints are **last-layer CPU pilots**, not reliable final
models. The real diagnostic misclassified a correct claim, found no error spans,
and proposed an unusable repair. Independent held-out evaluation is pending.
Do not present UI fixture tests or pilot execution as accuracy evidence.

## Interface behavior

- Answer progress counts completed stages: retrieval, drafting, verification,
  localization, repair/rechecking. It is not an elapsed-time percentage.
- Original Answer highlights exact model-localized spans. After Repair highlights
  only accepted replacements. Unresolved claims are not silently declared correct.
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

Commit code, documentation, tests, dependency files and notebooks. `.gitignore`
excludes virtual environments, models, uploaded documents, databases, logs,
review artifacts, caches and secrets. Do not force-add those paths.

Run `scripts/package_source.py` with the project Python to create
`data/exports/claimcheck-source.zip`: a source-only handoff with a SHA-256 manifest.
Do not delete local model/data folders just to make a small Git repository.
