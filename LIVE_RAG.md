# Local ClaimCheck RAG

Open http://127.0.0.1:8000/#workspace . Restart from the project PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe .\app.py
```

To restart an existing background instance, run
`.\.venv\Scripts\python.exe .\scripts\start_local_app.py`. It stops only app.py
processes belonging to this workspace, then starts a hidden server. Logs are in
`logs/server.err.log`, `logs/server.out.log`, and `logs/local-generator.log`.

## Local models and storage

- Default generator: **Qwen/Qwen3-4B-GGUF, Q4_K_M**, revision
  `bc640142c66e1fdd12af0bd68f40445458f3869b`, using official llama.cpp Windows CPU
  build `b12812`. The earlier 0.6B model failed a Kannada test and is not the default.
  Both are open downloads; inference has no API quota or paid provider.
- Embeddings: **BAAI/bge-m3**, revision
  `5617a9f61b028005a4858fdac845db406aefb181`, dense 1024-dimensional vectors,
  CPU float16, normalized. No GPU or Docker is used.
- Vector store: `chromadb.PersistentClient` at **data/chroma**. Collection
  `claimcheck_bge_m3_v1` uses cosine distance and `embedding_function=None`.
  BGE vectors are supplied explicitly for every upsert and query. Chroma does not
  download a default embedding model.
- SQLite: **data/claimcheck.sqlite3** stores documents, original page text, chunks,
  embeddings retained for migration, chat runs, verdicts and repairs. Raw upload
  bytes stay in **data/uploads**. Training datasets remain in their existing folders.
- Chunk IDs hash document ID, page, original character offsets and embedding
  revision. Metadata includes document ID, page, offsets and original chunk text.
  Chunks use 384 BGE tokenizer tokens with 64-token overlap, never cross a page,
  and preserve original Unicode character positions.
- Startup reconciles Chroma from saved SQLite chunks/vectors. Existing indexed
  files do not need re-uploading. Document removal deletes its Chroma chunks and
  marks the SQLite document inactive; old run evidence remains available for audit.

The app serializes heavy model work. It unloads BGE before local draft generation;
llama.cpp exits after the draft to release its RAM. Generation is CPU-bound and
can take a minute or longer. Prompt processing uses microbatches of 64 to reduce
memory after the initial 4B test approached the laptop's available RAM limit.

## Dashboard behavior

Upload PDF or TXT. The file list shows indexing status/errors and page count.
Image-only PDFs clearly report that OCR is unavailable. Mixed PDFs warn about
pages with no extracted text; only readable pages are indexed. UTF-8 and BOM-marked
UTF-16 TXT files are accepted; form feeds separate logical pages. Limits are
25 MB/upload, 300 PDF pages, and 2 million extracted characters per document.

The Sources selector restricts Chroma to the selected active document. The same
retrieval function/configuration is used for question retrieval, claim evidence,
the traditional baseline, and the custom pipeline. Document language is metadata;
it never determines question or answer language. Answer language is explicit in
the prompt; Match question uses script detection. English, Kannada and Hindi
generation can be selected, but custom supervised training targets English/Kannada.

Click [1]/[2] to view the actual stored source page with the exact passage
highlighted, plus a link opening the original PDF at that page. Offsets are Unicode
characters, including when text before the citation contains non-BMP characters.
Dark mode, mobile drawers, sample demo, and file removal are preserved. The sample
is explicitly a demo; real uploads produce an **unverified traditional RAG draft**.

Runs save the question, answer language, selected scope, retrieved passages/scores,
prompt, model/settings/revision, original draft, language retry attempts, timing,
usage and errors. Failed runs do not overwrite completed runs. Runs reload in the
dashboard. A wrong requested script is flagged and receives at most one local
translation retry; this is language handling, not hallucination repair. All original
attempts remain saved. Passing a script check does not prove translation quality.

Custom pipeline mode requires fully trained, reviewed, independently evaluated
models at `data/models/custom/{verifier,localizer,repair}`. Until then it retains
the traditional draft and reports missing models instead of pretending verification
ran. See TRAINING_GUIDE.md and REVIEW_GUIDE.md.

## Configuration and privacy

`.env` is local and Git-ignored; `.env.example` documents settings. Default:

```text
GENERATION_PROVIDER=local
LOCAL_GENERATOR_ENGINE=llama_cpp
LOCAL_MAX_NEW_TOKENS=192
RAG_TOP_K=4
```

Gemini is retained only as an explicit optional adapter. It is never called in
local mode; no paid fallback or billing action exists. Its fixture tests exercise
missing-key, Free-tier guard, and quota errors. No live Gemini quota/account check
was completed, since the requested default changed to local inference.

## Reproduce checks

Latest live results: EN->EN, KN->EN, KN->KN answered the authored closing-time
fact correctly; Hindi smoke also did. EN->KN passed the script check but produced
poor, truncated text: this remains a quality failure, not a passed language test.
CPU generations took approximately 63-125 seconds in the four-case retest.
Reports retain the earlier Telugu output and all drafts for comparison.
Installed Edge browser QA passed upload, scoped local generation, [1]/[2] source
dialogs, removal, reload, dark mode and mobile layout with no JavaScript errors.

```powershell
.\.venv\Scripts\python.exe .\tests\test_rag.py
.\.venv\Scripts\python.exe .\tests\test_training_data.py
.\.venv\Scripts\python.exe .\scripts\test_live_rag.py
```

The first suite uses explicit embedding/Gemini fixtures to test API contracts,
quota retention, migration, scope, deletion and historical citations. The second
checks review/source isolation and real tokenizer offsets. The live script uploads
authored PDF/TXT files through HTTP and uses real BGE-M3, Chroma and local Qwen
generation. Reports live in `data/reports/`; they distinguish fixture tests from
live calls. Browser testing uses installed Edge, not a new browser installation.

Download/resume commands (from the project folder):

```powershell
.\.venv\Scripts\python.exe .\scripts\download_embedding_model.py
.\.venv\Scripts\python.exe .\scripts\download_quantized_generator.py
.\.venv\Scripts\python.exe .\scripts\download_training_models.py --models xlmr repair
```

Model downloads are pinned and reused/resumed through Hugging Face's download
cache. The app serves only the HTML, static assets and explicit document APIs;
the project directory and .env are not exposed as static files.


## Custom-only UI and indexing progress (latest)
- Removed pipeline selector; new questions use /api/custom/query exclusively.
  Missing trained/evaluated models return 503 BEFORE generation, and UI disables
  Send with an explicit notice. Existing unverified drafts remain saved history.
- Animated progress while counting, then percentage and completed/total embedded
  chunks from SQLite indexing_progress. Interrupted indexing resumes stable-ID
  saved vectors. Current 41-page upload retained through app restart.
- Tested five existing RAG fixture tests plus a new resume/progress/custom-gate
  test. Edge confirms progress, absent selector, disabled Send, zero JS errors.
- Re-imported review sheet: 0 human-reviewed records. No additional training
  launched while indexing with approximately 0.95 GiB available RAM. Full training
  still needs reviewed Kannada spans/correction pairs and free Colab GPU access.
  Smoke checkpoints remain non-deployable. See REVIEW_GUIDE.md and TRAINING_GUIDE.md.


## 2026-11-28 interface and actual readiness
All three CPU pilots completed and are installed, but the authored real diagnostic
failed: a correct claim was called contradicted, no spans were found, and repair
returned an unusable proposal. See data/reports/cpu_pilot_diagnostic.json.
The app uses a compact CPU-pilot label rather than repeated yellow warnings.
Original Answer / After Repair use existing tabs and red/green styling. Only
accepted model corrections appear as live repairs; unresolved text stays unchanged.
An optional injected-error demonstration modifies a display copy and restores the
saved draft, explicitly labeled scripted, not model-generated repair.
Processing uses an indeterminate bar and elapsed time, never fabricated percentages.
UI test: scripts/test_repair_ui.py uses an explicit model response fixture. Passed
all controls, highlighting, demo separation, history reload and no JS errors.


Latest update: injected-error UI and code removed. Progress now counts five actual
completed stages, not elapsed-time percentage. Kannada/Hindi default budget is
768 tokens and answers are prompted to preserve exact numeric choices. Before/after
views show only localized model spans and accepted repairs; no fabricated success.
See README.md for clean GitHub/team setup and source-only package instructions.


## Memory and latency update
BGE runs in a private stdin/stdout worker; unloading ends that process so Torch
allocations do not stay in the web server. Vectors/model revision remain unchanged.
Top-k defaults to 2; this reduces context but may miss multi-passage evidence.
A real draft-only query took 206 seconds after this change vs 248 seconds in an
earlier run. Startup dropped 112 to 59 seconds; cache conditions were not controlled.
Do not advertise these as guaranteed speedups or full-pipeline latency.
The repair-v2 candidate failed its diagnostic and was not installed. See the
current PROJECT_PROGRESS.md and TRAINING_GUIDE.md rather than older pilot notes.
