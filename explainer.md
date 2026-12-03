# How ClaimCheck works

This is a guide to the **current code**, not a proposed design. ClaimCheck runs locally on a Windows CPU. FastAPI serves the existing HTML dashboard and the API. A document question goes through retrieval, a Qwen draft, claim verification, optional error localization, and optional repair. English and Kannada are the trained target languages; Hindi output is available through the multilingual generator, but there is no separate Hindi training set or final Hindi evaluation here.

The installed custom checkpoints are usable but **experimental**. `custom_engine.status()` currently reports `ready: true`, while all three manifests say `final_evaluation_completed: false`. A green label or accepted repair is a model-assisted decision to inspect against its cited page, not a guarantee of factual correctness.

On a fresh clone, [`setup.ps1`](setup.ps1) pulls the 25 Git LFS custom-model parts, creates `.venv`, installs Python packages, verifies/reassembles the three custom checkpoints, downloads BGE-M3, Qwen GGUF, and the llama.cpp CPU runtime, then starts the app. The dashboard and API use the same FastAPI server; no separate frontend server is needed.

## The whole flow at a glance

```mermaid
flowchart TD
    A[Upload PDF or TXT] --> B[Extract text per page]
    B --> C[BGE-M3 tokenizer: 384-token chunks, 64-token overlap]
    C --> D[BGE-M3 dense vectors]
    D --> E[SQLite: files, pages, chunks, vector copy]
    D --> F[Persistent Chroma: searchable vectors]
    Q[Question + document scope + answer language] --> G[Embed question and retrieve cited chunks from Chroma]
    F --> G
    G --> H[Local Qwen3-4B GGUF writes original draft]
    H --> I[Split draft into claims; retrieve evidence again for each claim]
    I --> J[XLM-R verifier + conservative source checks]
    J -->|flagged claim| K[XLM-R localizer marks character spans]
    K --> L[mT5-small proposes a corrected claim or UNRESOLVED]
    L --> M[XLM-R verifier rechecks proposal]
    M -->|supported, confidence at least 0.70| N[Accept correction]
    M -->|otherwise| O[Keep original claim unresolved]
    J -->|no repair needed| P[Keep original draft]
    N --> R[Dashboard: Original Answer / After Repair]
    O --> R
    P --> R
```

The five visible answer stages are **retrieve**, **draft**, **verify**, **localize if needed**, and **repair if possible**. The progress bar counts completed stages; it is not a time estimate. A stage can be skipped when no claim needs it.

## 1. Upload, pages, and chunks

The browser sends a PDF or TXT file to `POST /api/documents`. The API accepts at most 25 MB per file. [`rag.py`](rag.py) saves the original bytes under `data/uploads/` with a new document ID, records the document in SQLite, and starts indexing in a background worker. The UI polls indexing progress; a document becomes searchable only when its status is `ready`.

- For a PDF, `pypdf.PdfReader` extracts text **page by page**. The original PDF is kept for a page preview. An encrypted PDF is rejected, and the current limit is 300 pages. An image-only PDF has no extractable text: the app reports that OCR is unavailable instead of pretending it indexed the images.
- For TXT, UTF-8 (including a UTF-8 BOM) and UTF-16 with a BOM are accepted. A form-feed character (`\f`) separates TXT “pages”; otherwise the file is one page.
- The extracted page text goes into SQLite's `pages` table. Chunk offsets refer to this **extracted text**, not to pixel locations in the PDF. No chunk crosses a page boundary. The app rejects more than two million extracted characters in one document.

[`embeddings.py`](embeddings.py) uses the **BGE-M3 tokenizer's character offsets**. It takes up to 384 tokens at a time and advances by 320 tokens, giving a 64-token overlap. The code keeps the exact substring `page_text[start:end]` for every nonblank chunk. For example, a 700-token page normally gives windows starting at token 0, 320, and 640 (the last window is shorter). The offsets are zero-based, start-inclusive, and end-exclusive.

Each chunk gets a stable SHA-256 ID from the document ID, page number, start/end offsets, and BGE-M3 revision. Its text, page, offsets, and float32 embedding are saved in SQLite; the same ID, text, metadata, and explicit embedding are inserted into Chroma. Embeddings are calculated in batches of eight chunks. `indexing_progress` records the completed and total chunk counts shown under the file in the dashboard.

## 2. What happens when you ask a question

The live dashboard uses [`static/live.js`](static/live.js) to send `POST /api/custom/query` with a body like:

```json
{"question":"What was the final total?","scope":"document-id-or-null","answer_language":"kn"}
```

[`app.py`](app.py) validates that the question is nonblank and at most 4,000 characters. `scope` is either one selected document ID or `null` for all active, ready documents. `answer_language` is `en`, `kn`, `hi`, or `auto`. There is **no elaborate grammar parser**: the whole question is embedded for retrieval. [`rag.py`](rag.py) also counts Kannada, Devanagari, and Latin characters to record a rough question language. With `auto`, Kannada or mixed Kannada questions select Kannada, Hindi questions select Hindi, and other questions select English. The language of the PDF/TXT does not force the answer language.

For example, an English PDF and English question can still request a Kannada answer. BGE-M3 retrieves from the English document; the separate `answer_language: "kn"` instruction goes to Qwen. This is why question, document, and answer languages are independent settings.

The question is embedded with the **same BGE-M3 model and revision** used at indexing. Chroma searches the `claimcheck_bge_m3_v1` collection using cosine distance and a `doc_id` metadata filter. The default `RAG_TOP_K` is **2** passages (configurable from 1 to 6). The displayed similarity is `1 - distance`: it is a retrieval score, **not** a factuality verdict. Each result carries a `[1]`-style citation number, document ID/name, page, original chunk offsets, and text. A selected document limits both this first retrieval and the later claim-level retrieval.

[`generation.py`](generation.py) builds a prompt with those numbered passages, the question, and the requested answer language. It tells the generator to use only evidence, preserve exact numbers, cite `[1]`/`[2]`, state uncertainty when evidence is missing, and name conflicting values rather than guess. The default generator is **Qwen/Qwen3-4B-GGUF, Q4_K_M**, run locally by `data/tools/llama.cpp/llama-server.exe` on CPU. [`quantized_generation.py`](quantized_generation.py) starts that server for the request, uses temperature 0, then stops it to release memory. English defaults to 192 output tokens; Kannada/Hindi use a larger 768-token budget. If the requested Kannada/Hindi script is missing, Qwen gets one translation retry. The first generation attempt is retained as `original_draft`; the draft sent onward is the answer-language attempt. `gemini_client.py` remains as an explicit configuration option, but **the default live path is local Qwen and needs no API key**.

The run is saved with the retrieved passages, prompt, model settings, language choice, and original draft before custom inference. If no indexed passage is found, the app returns a `no_evidence` result rather than inventing an answer.

## 3. Verification, localization, and repair

### Claim verification

[`custom_engine.py`](custom_engine.py) splits Qwen's draft into sentence-like claims while keeping each claim's exact start/end position in the original draft. It avoids splitting at decimal points and keeps trailing citation markers with a sentence. Each claim is used as a **second retrieval query** against Chroma. Its new passages are merged with the original question passages, deduplicated by chunk ID, and joined as evidence.

[`scripts/custom_infer.py`](scripts/custom_infer.py) loads the trained **XLM-R base sequence classifier** from `data/models/custom/verifier/`. It feeds `(evidence, claim)` to the tokenizer, truncates to 256 tokens at inference, and returns one of:

| Verifier label | Meaning |
| --- | --- |
| `supported` | The supplied evidence appears to support this claim. |
| `contradicted` | The claim appears to conflict with the evidence. |
| `insufficient` | The supplied evidence does not establish either conclusion. |

The maximum softmax probability is saved as `confidence`; it is **not calibrated proof**. [`claim_grounding.py`](claim_grounding.py) preserves the raw result as `model_verdict`, then applies narrow source checks. For example, it may promote a claim containing the exact ordered numeric values found in evidence, or an explicit “not established” answer when the source itself says the information is missing. This can still miss meaning and context. The separate answer-level `answerability` card may say `not_established`; that is a UI/source category, **not** a fourth XLM-R class. An explicit source conflict is marked insufficient.

These literal and absence checks are regex-based and weighted toward English source wording. They do not provide a full multilingual semantic proof; Kannada and Hindi cases can therefore be missed or misclassified.

### When localization runs

The model does **not** localize every answer. A claim enters repair when it is assertive, is not already supported, has evidence, and has either a strong verifier contradiction (`confidence >= 0.65`) or an explicit relevant “not recorded/reported/established” statement in the source. A simple low-confidence `insufficient` result alone usually stays unresolved without invoking the repair model. A draft that picks one of two explicitly conflicting source numbers takes the special abstention path described below.

For a flagged claim, the trained **XLM-R token classifier** in `data/models/custom/localizer/` predicts `O`, `B-HALLUCINATION`, or `I-HALLUCINATION` for claim tokens. Tokenizer offset mappings locate those tokens in the claim; overlapping token spans are merged and shifted by the claim's original-draft offset. The dashboard can therefore mark the exact predicted phrase in red. If a flagged claim has no predicted span, the UI may highlight the full claim, which is a fallback rather than exact localization. The UI checks that highlighted text really matches the draft before drawing it.

### How repair actually works

1. The trained **mT5-small sequence-to-sequence model** in `data/models/custom/repair/` receives an instruction, the flagged claim, and its retrieved evidence. The current `claim-first-v2` input keeps the claim first and then fills the remaining 256-token input window with evidence. It generates at most 96 new tokens.
2. Its training target is an explicit, minimally corrected **full claim** where a supported replacement was reviewed. When no replacement can be established, the target is `UNRESOLVED`. The prompt asks for minimal change, but there is no edit-distance rule guaranteeing that its output is minimal.
3. Empty output, `UNRESOLVED`, an unfilled `<extra_id_...>` token, or output without letters/numbers is rejected. A nonempty candidate is stored as a **proposal**, not immediately shown as a verified fix.
4. The same XLM-R verifier checks `(evidence, proposed claim)` again. Only a proposal predicted `supported` with confidence **at least 0.70** becomes `repair.status = accepted`. Otherwise the original wording remains and repair status is `unresolved`. Rechecking reduces some bad replacements but does not independently prove them correct.
5. “After Repair” replaces only accepted **whole claims** in the displayed draft and highlights the replacement green. “Original Answer” keeps the original draft and its flagged red spans. If no correction was accepted, the UI does not create a duplicate repaired-answer tab. The saved run retains both the proposal and recheck result for inspection.

The final acceptance gate in `scripts/custom_infer.py` is short:

```python
if proposal['verdict'] == 'supported' and proposal['confidence'] >= .7:
    repair.update(status='accepted', text=proposal['text'])
else:
    repair['reason'] = 'The proposed correction did not pass verifier rechecking.'
```

The reason is kept in saved data for inspection; the normal evidence panel does not show that internal failure sentence. The repair model itself does not directly rewrite the original saved draft.

**Concrete example (illustrative, not a measured test):** evidence says “1,248 observations were retained,” while a draft says “1,284 observations were retained.” If the verifier strongly flags that claim, the localizer can mark `1,284`. If mT5 proposes the full claim with `1,248` and the verifier accepts it at `>= 0.70`, the replacement appears green. If the source actually gives both numbers without resolving the conflict, neither number should be asserted as the repaired fact.

There is a **separate conflict rule** in `custom_engine.py`. If the question offers exactly two numbers, a retrieved passage explicitly discusses a conflict and contains both numbers near the conflict wording, and the draft chooses only one, the app creates a cited “the sources conflict; the correct value cannot be determined” answer. It marks the chosen number in the original draft and shows that abstention after the toggle. **This is a rule-based evidence abstention, not a correction generated by mT5.**

If the three custom checkpoints are unavailable, the API can use an older reviewed-verifier checkpoint plus a second Qwen evidence recheck when that checkpoint is ready. The installed three-model route above is the primary path; the fallback is labeled experimental and is not the same as mT5 repair.

## What lives under `data/`

| Location | Role in this project |
| --- | --- |
| `data/models/bge-m3/` | Pinned **BAAI/bge-m3** weights/tokenizer. Runtime multilingual chunk and query embeddings. |
| `data/models/qwen3-4b-gguf/` | Pinned **Qwen3-4B Q4_K_M GGUF**. Runtime draft generation and, only in the fallback route, a second answer recheck. |
| `data/models/custom/verifier/` | Fine-tuned XLM-R sequence classifier for the three claim verdicts. Runtime. |
| `data/models/custom/localizer/` | Fine-tuned XLM-R token classifier for hallucination BIO spans. Runtime when needed. |
| `data/models/custom/repair/` | Fine-tuned mT5-small that proposes corrected claims or `UNRESOLVED`. Runtime when needed. |
| `data/models/xlm-roberta-base/`, `data/models/mt5-small/` | Base checkpoints used to train the custom models; the live path loads the `custom/` checkpoints instead. |
| `data/tools/llama.cpp/` | Native CPU `llama-server.exe` and runtime files used to run the GGUF generator. This is **software**, not another language model. |
| Other `data/tools/` folders | Local training/recovery work and old upload logs; they are not part of the normal question path. |
| `data/uploads/` | Original uploaded PDF/TXT bytes. |
| `data/claimcheck.sqlite3` | Document/page/chunk records and saved run data. |
| `data/chroma/` | Persistent vector search index. |
| `data/raw/`, `data/prepared/`, `data/review/` | Original public data, prepared source-isolated examples, and the candidate/review records. |
| `data/exports/model-release/parts/` | The 25 Git LFS parts used to restore the three custom models on a clone. `model-release.json` checks their hashes. |
| `data/checkpoints/`, `data/reports/`, other exports | Training experiments, metrics/audits, and handoff artifacts; not required for a normal live question. |

**Why these model families?** BGE-M3 puts English and Kannada passages/questions into a shared dense-search space. A quantized Qwen3-4B can draft multilingual answers locally on CPU without an API quota. XLM-R is a multilingual encoder suited to both sentence-pair classification and token-level labels, so the verifier and localizer use separate fine-tuned heads on that base. mT5-small is a multilingual text-to-text model, allowing a complete corrected claim or `UNRESOLVED` as output. These are engineering choices, not proof that the trained models outperform a baseline.

`data/tools/` holds downloaded runtime files and local experiment artifacts. The tracked `scripts/` folder holds the reproducible commands:

| Script group | Purpose |
| --- | --- |
| `download_embedding_model.py`, `download_quantized_generator.py`, `restore_custom_models.py` | Fetch BGE-M3/Qwen/runtime and verify/reassemble the custom LFS models during setup. |
| `download_data.py`, `prepare_data.py`, `verify_data.py` | Fetch official RAGTruth/IndicXNLI, prepare source-safe splits, and audit labels/offsets. |
| `build_review_candidates.py`, `import_reviewed.py`, `train_engine.py` | Create candidate cases, import reviewed decisions, and train/resume the three custom tasks. |
| `embedding_worker.py`, `custom_infer.py` | Separate runtime processes for embedding and custom-model inference, keeping CPU memory manageable. |
| `start_local_app.py` | Start/restart the FastAPI app in a local background process. |

## Which datasets trained what?

| Data | What it really provides | How ClaimCheck uses it |
| --- | --- | --- |
| **RAGTruth English QA** (`ParticleMedia/RAGTruth`) | Original RAG answers, source passages, exact character spans and four hallucination types. Prepared counts: 4,524 train, 498 validation, 900 official test. It does **not** give a gold three-way evidence verdict or corrected answer. | Main English span supervision for the XLM-R localizer. Original span types are collapsed to BIO hallucination/not-hallucination tokens for this task. |
| **IndicXNLI Kannada `kn`** (`Divyanshu/indicxnli`) | Premise/hypothesis pairs with official integer labels `0 = entailment`, `1 = neutral`, `2 = contradiction`. Prepared counts: 392,567 train, 2,490 validation, 5,010 test. No hallucination spans or repairs. | An earlier Kannada NLI stage for the XLM-R verifier. Training maps entailment → supported, neutral → insufficient, contradiction → contradicted. The training notebook used a bounded 12,000-row subset for this stage. |
| **ClaimCheck reviewed bilingual cases** (`data/review/`) | Evidence, English/Kannada claims, reviewed verdicts, exact error spans, and full correction targets or `UNRESOLVED`. Candidates include wrong numbers, dates, names, negation, unsupported additions, and correct claims. | Adapts the verifier, adds Kannada/English span examples to the localizer, and supplies explicit mT5 repair pairs. The currently imported file contains **74 reviewed records: 56 train and 18 validation**. It contains **no independently reviewed test record**. |
| **SciFact** (`data/raw/scifact/`, `data/prepared/scifact/`) | Scientific claims with support/contradiction rationales; the preparation script also derives some insufficient pairs from cited abstracts without rationales. | Downloaded/prepared as an additional research source, but **not used by the installed three-model training path in `training_data.py`**. |

The 100 bilingual *candidates* were created from public passages and real RAGTruth drafts, with machine-written mutations/translations. A candidate is not a human-reviewed label. The imported reviewed file is smaller than the candidate sheet. Splits are assigned by source before augmentation; RAGTruth's official test split is preserved, and prepared source/passage groups are kept out of other splits. The installed checkpoint manifests record 56 human-reviewed training examples and `final_evaluation_completed: false`; validation loss is not proof of real-world accuracy. Some older training-guide text predates these installed checkpoints, so use the current manifests for checkpoint status.

For RAGTruth, `scripts/prepare_data.py` joins `response.jsonl` to `source_info.jsonl` on `source_id`, preserves the original response and evidence records, and checks every annotated substring against its saved character offsets. For IndicXNLI it reads only the `kn` configuration and validates the official integer-to-label mapping before making the training remap shown above.

Raw public datasets and prepared training files are local and Git-ignored. The review records and the 25 custom-model LFS parts are in GitHub. A clone can **run** the app after setup without redownloading the raw training datasets; reproducing the training data preparation requires the separate download scripts.

## Why Chroma, SQLite, and NumPy all appear

- **ChromaDB** is the persistent vector index at `data/chroma/`. It accepts BGE-M3 vectors supplied explicitly by the app and performs cosine search with document-ID filtering for both question retrieval and claim-level evidence retrieval. It survives restarts. No Docker service is used.
- **SQLite** is the source of record at `data/claimcheck.sqlite3`: document status, original extracted pages, chunk text/offsets, a copy of each embedding, indexing progress, run payloads, verdicts, and repairs. If Chroma is missing or stale, `RAGStore.rebuild_index()` repopulates it from active, ready SQLite chunks without reuploading documents.
- **NumPy** stores and converts float32 embeddings between BGE-M3, SQLite blobs, and Chroma. The current ranking is **Chroma cosine search**, not a separate manual NumPy scan. The older `rag.py` module docstring still mentions NumPy retrieval; the executable `retrieve()` method uses Chroma.

Removing a document marks it inactive in SQLite and deletes its vectors from Chroma, so later questions cannot retrieve it. The original upload and page text remain locally for saved historical citation previews; “Remove” is not a secure disk erase. Clicking `[1]` or `[2]` requests the saved run's citation, opens its exact extracted page and excerpt, and offers the original PDF at `#page=N`.

## Code tour: the three main Python files

### [`rag.py`](rag.py): document storage and the baseline draft

| Code block | What it does |
| --- | --- |
| `language()` and `RAGStore.__init__()` | Detect a rough question/document script; create the SQLite tables, Chroma persistent collection, and one background indexing worker. On startup, mark interrupted drafts and resume interrupted document indexing. |
| `stable_chunk_id()`, `upsert_chunks()`, `rebuild_index()` | Give chunks repeatable IDs, pass explicit stored vectors and metadata to Chroma, and reconcile Chroma with active SQLite chunks after a restart. |
| `upload()` and `index()` | Validate/save PDF/TXT, extract each page, call `embedder.chunks()`, embed batches, save exact extracted substrings and offsets, and update progress until `ready`. |
| `remove()` and `page()` | Exclude a file from future retrieval while retaining page text for historical run citations. |
| `retrieve()` | Embed the whole query, filter active ready documents (and selected `scope`), ask Chroma for the top cosine matches, return numbered passages with page and excerpt offsets. |
| `save_run()`, `runs()`, `run()`, `query()` | Save the question, scope, retrieved evidence, prompt/settings, and draft; call generation; record failures without discarding evidence. `query()` is the **traditional RAG draft** before `custom_engine` runs. |

The key lookup is conceptually:

```python
vector = embedder.encode([question])[0]
matches = chroma_collection.query(
    query_embeddings=[vector.tolist()],
    where={"doc_id": {"$in": active_document_ids}},
    include=["documents", "metadatas", "distances"],
)
```

### [`embeddings.py`](embeddings.py): one embedding space for pages and questions

| Code block | What it does |
| --- | --- |
| `MODEL_ID`, `MODEL_REVISION`, `download_model()` | Pin and download `BAAI/bge-m3` into `data/models/bge-m3/`. |
| `InProcessEmbedder.load()` | Load `SentenceTransformer` on CPU, set a 512-token maximum and two PyTorch threads. |
| `InProcessEmbedder.chunks()` | Use tokenizer offset mappings for 384-token windows stepping by 320, preserving original extracted page substrings. |
| `InProcessEmbedder.encode()` | Produce normalized float32 dense vectors for both chunks and queries. Normalization and Chroma's cosine distance make the vectors comparable. |
| `Embedder` and `scripts/embedding_worker.py` | Run heavy PyTorch embedding work in a separate local process using newline-delimited JSON messages. The app can terminate that worker before loading Qwen/custom models to return CPU RAM to Windows. |

The chunk boundary rule is:

```python
for first in range(0, len(tokens), 320):
    window = tokens[first:first + 384]  # 64-token overlap
    start, end = window[0][0], window[-1][1]
    chunk_text = page_text[start:end]
```

### [`custom_engine.py`](custom_engine.py): orchestrate the custom checks

| Code block | What it does |
| --- | --- |
| `status()` | Require all three real custom checkpoints, large weight files, reviewed adaptation data, and non-smoke manifests. Report missing independent final evaluation as a warning rather than claiming accuracy. |
| `split_claims()` | Keep sentence-like text and original-draft offsets; do not rebuild the answer from normalized text. |
| `apply_custom()` | Retrieve additional Chroma evidence for each claim, release the embedder, run `scripts/custom_infer.py` in a separate process, collect progress/results, derive answerability, and save claim verdicts/repairs in SQLite. |
| `conflicting_choice_answer()` | Handle the narrow two-number source-conflict case with a cited abstention; label it separately from an mT5 repair. |
| `verifier_review_status()` / `apply_verifier_review()` | Optional older verifier-only fallback with a local Qwen recheck when the full custom route is unavailable. |

The main orchestration is approximately:

```python
claims = split_claims(run["draft"])
for claim in claims:
    more = store.retrieve(claim["text"], run["scope"], top_k)
    claim["evidence"] = merge_original_and_new_passages(run["passages"], more)
store.embedder.unload()
results = run_custom_infer_subprocess(claims)  # verifier -> localizer -> repair -> recheck
store.save_run(results_with_original_draft_and_evidence)
```

The helper calls in this last snippet are **explanatory pseudocode**. Their actual implementation is the loop and `subprocess.run()` inside `apply_custom()`.

## The dashboard and saved state

[`ClaimCheck.html`](ClaimCheck.html) contains the original design and a separate sample/demo path. The actual uploaded-document workspace is connected by `static/live.js`. That script chooses the document scope and answer language, polls the five stages, renders claim/evidence colors, switches between Original Answer and an actual accepted After Repair version, and opens saved page citations. The home-page demo examples are simulated; they are not results from the trained models.

The live chat uses a browser session ID. Run rows are deleted when that session ends, after inactivity, or at app restart; uploaded documents, SQLite document/page/chunk records, and Chroma vectors remain on this computer. `data/uploads/`, SQLite/Chroma, raw/prepared datasets, base weights, Qwen, and the llama.cpp runtime are not in Git; the code/review files and custom-model LFS release are. A fresh clone therefore starts with no uploaded documents.

For the current app, run `powershell -ExecutionPolicy Bypass -File .\setup.ps1` once in a fresh clone; later run `.\.venv\Scripts\python.exe scripts/start_local_app.py`. The dashboard is at `http://127.0.0.1:8000/` and the health endpoint is `/api/health`.
