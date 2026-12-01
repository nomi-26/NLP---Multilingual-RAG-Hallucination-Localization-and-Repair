# ClaimCheck

Local document Q&A with BGE-M3 retrieval, persistent ChromaDB, SQLite,
Qwen3-4B GGUF generation, and experimental XLM-R verifier/localizer plus mT5
repair. Windows CPU application; no Docker, Node.js, paid API or GPU required.

## Fresh clone and run on Windows

Install Python 3.14 from [python.org](https://www.python.org/downloads/windows/),
Git for Windows, and [Git LFS](https://git-lfs.com/) if needed. The tested Python
version is 3.14.6. In PowerShell:

```powershell
git clone https://github.com/nomi-26/NLP---Multilingual-RAG-Hallucination-Localization-and-Repair.git
cd NLP---Multilingual-RAG-Hallucination-Localization-and-Repair
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

The clone includes 25 checked Git LFS parts for the three custom models. `setup.ps1`
pulls the parts, verifies and reassembles each archive, restores the models,
creates `.venv`, installs packages, downloads pinned
BGE-M3 and Qwen GGUF weights plus the CPU runtime, and starts the app. First
setup downloads several gigabytes. Open http://127.0.0.1:8000/.

For later starts, run:

```powershell
.\.venv\Scripts\python.exe scripts/start_local_app.py
```

If you already have the three archives locally, put the
`claimcheck-{verifier,localizer,repair}.zip` assets in one local folder and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -ModelAssets 'C:\path\to\model-assets'
```

Configuration is in `.env.example`; no API key is required for local use.
Never commit `.env`. Upload a searchable PDF or UTF-8 TXT and wait for indexing
to finish.

## Custom checkpoints and limitations

The verifier, localizer, and repair checkpoints were fully trained in Colab and
are available for **experimental** use. They have not passed independent
held-out evaluation. A direct diagnostic misclassified a supported claim as
insufficient. Do not present the pipeline as accurate or production ready.
The original draft and model decisions remain inspectable. Training instructions
are in `TRAINING_GUIDE.md`; reviewed source records are tracked under
`data/review/`.

## Interface behavior

- Questions run local Qwen generation, XLM-R verification and span localization,
  and mT5 correction proposals. Corrections require verifier rechecking.
- Progress counts completed stages, not elapsed-time percentage.
- The five visible stages are retrieval, draft generation, claim verification,
  localization when needed, and repair when needed. Skipped stages are labeled
  as skipped after the answer completes.
- The evidence panel distinguishes a supported answer (green), conflicting
  records (amber), and a requested fact not established by the PDF (red).
  "Not established" is kept separate from a direct contradiction: lack of an
  answer is not proof of the opposite claim.
- Experimental verifier outputs are retained alongside conservative literal
  evidence checks. Supported facts and explicit abstentions skip localization
  and mT5 repair; unsupported assertive claims can enter that path.
- Original Answer highlights localized spans. After Repair highlights accepted
  replacements or a cited abstention for an explicit source conflict. No
  duplicate repair tab appears when there is no revision.
- If a two-number question has explicitly conflicting source values and the
  draft chooses one unsupported value, the choice is shown in red and a cited
  "cannot determine" response in green. This is an evidence-grounded abstention,
  not an mT5 verified number repair.
- No injected errors or scripted repair demonstrations are in the live UI.
- Chats are session-only. Uploaded documents and indexes remain local.
- Kannada/Hindi output budget defaults to 768 tokens; long answers can still be
  incomplete and take longer on CPU.

## What the clone contains

| Folder | In Git? | How it is used |
| --- | --- | --- |
| `data/review/` source records | Ordinary Git | Training and reproducibility; not needed for serving |
| `data/exports/model-release/parts/` 25 parts | Git LFS | Setup verifies and reassembles the three model archives |
| `data/models/custom/` | No | Restored from the three checked archives |
| BGE-M3, Qwen GGUF, `data/tools/` | No | Setup downloads pinned upstream files |
| `data/raw/`, `data/prepared/`, other exports | No | Rebuild only when working on data or training |
| `data/uploads/`, SQLite, Chroma | No | Created locally by the app |

Use `git clone` with Git LFS installed. If the model parts in a clone contain only
LFS pointer files, run `git lfs pull` in the repository. Setup never enables
billing or switches to a paid provider.

## Updating the model archives

The model archives and their 100 MiB LFS parts are built from the installed checkpoints:

```powershell
.\.venv\Scripts\python.exe scripts/package_model_release.py
git lfs install
git add model-release.json data/exports/model-release/parts/
git lfs ls-files
git commit -m "Include custom model archives through Git LFS"
git push
```

`git lfs ls-files` must list the model parts before pushing. The original ZIPs
stay local and ignored. `.gitattributes` marks parts as LFS objects; smaller
parts make an interrupted upload easier to retry. GitHub Free's LFS quota is
limited, so check usage
before repeated large clones.

## Development

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe tests/test_rag.py
.\.venv\Scripts\python.exe tests/test_training_data.py
.\.venv\Scripts\python.exe scripts/test_repair_ui.py
```

Browser tests use installed Microsoft Edge and explicit response fixtures.
See `LIVE_RAG.md`, `DATA_PREPARATION.md`, `REVIEW_GUIDE.md` and
`TRAINING_GUIDE.md`. `scripts/package_source.py` makes a source/review
handoff ZIP; it excludes model archives.
