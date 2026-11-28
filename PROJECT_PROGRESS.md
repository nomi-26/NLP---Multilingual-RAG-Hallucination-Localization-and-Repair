# ClaimCheck handoff - 2026-11-28

## Environment
Native Windows, i5-7200U, 4 logical CPUs, 7.88 GiB RAM; CPU-only Torch.
Project .venv Python 3.14.6. No Docker, Node.js or paid provider required.

## Completed
- Existing HTML dashboard preserved; FastAPI serves it and /api/health.
- PDF/TXT original pages and metadata in SQLite; BGE-M3 explicit vectors in
  persistent Chroma. Scoped question/claim retrieval, citations, deletion and
  resumable indexing are implemented. Default top-k is now 2, configurable.
- Qwen3-4B Q4_K_M local generator. EN/KN/HI selectable independently from question.
- Actual five-stage progress; session-only chats; original/repair tabs with real
  predicted spans and accepted corrections. No injected-error UI or hidden injection.
- Official RAGTruth + Kannada IndicXNLI prepared with provenance/source isolation.
- Imported 51 reviewed TRAIN rows (27 EN / 24 KN). Reviewer IDs optional.
- Installed verifier/localizer/repair CPU pilots are explicitly experimental.
  Their real diagnostic failed; do not claim reliable detection or repair.
- Fixed repair-input defect: old format omitted claim marker in 27/51 examples.
  Shared claim-first input helper, deterministic epoch shuffle, weighted class
  losses, best-validation checkpoint selection and patience now implemented.
- Fresh repair-v2 decoder training completed: 153 updates, 460 seconds, 25.18M
  trainable parameters. Epoch losses 19.68 / 8.10 / 4.72. Authored diagnostic 0/3:
  malformed sentinel output remains. Candidate is NOT installed.
- Enabled repair decoder cache; invalid sentinel proposals skip re-verification.
  Legacy installed pilots retain their original input format; v2 uses new format.
- BGE now runs in a separate worker and exits before generation to release memory.

## Tested / measured
- Nine RAG/backend tests and five data/tokenizer/source-isolation tests passed.
- Tiny real XLM-R test exercises checkpoint selection and optimizer resume.
- Real worker: 2 x 1024 vectors, correct offsets, process exits; parent ~29 MB RSS.
- Real uploaded test-corpus query with 2 chunks: 248 s before worker, 206 s after;
  identical answer accurately describes conflicting 1,248 and 1,284 records.
  Qwen startup 112 -> 59 s. These are NOT controlled cold/warm benchmarks and
  EXCLUDE custom verification. Overall application is still slow on this laptop.
- Reports: data/reports/query_latency_before_worker.json, query_latency_v2.json,
  embedding_worker_check.json, repair_v2_training_summary.json,
  repair_v2_diagnostic.json, training_input_audit.json.

## Blocked / next
- 20 validation reviews and 20 independent test reviews remain pending.
- Full-model training requires user-authorized free Colab GPU runtime. Notebook
  and source/review bundle regenerated, syntax checked, but no Colab execution.
- Exact review/upload/runtime/resume/export instructions: TRAINING_GUIDE.md.
  Full v2 recipe uses 512-token inputs and new Drive checkpoints-v2 directory.
- No improved checkpoint has passed quality evaluation. Do not promote repair-v2.

## Run / handoff
Open http://127.0.0.1:8000/ . Restart from project PowerShell:
`.\.venv\Scripts\python.exe scripts/start_local_app.py`
Source-only GitHub handoff: data/exports/claimcheck-source.zip, generated with
scripts/package_source.py. Setup: README.md. Private .env, uploads, weights,
SQLite/Chroma, logs and .venv are ignored. Older progress history is in data/backups.

Final resumed-session verification: nine backend tests, five data/input tests, tiny real XLM-R best-checkpoint/resume test, real worker lifecycle/vector checks all passed. After restart, dashboard and health HTTP 200; actual scoped API retrieval returned two passages from the selected uploaded test corpus. App is running. Full Colab training/evaluation remain unexecuted; repair-v2 candidate remains excluded.
