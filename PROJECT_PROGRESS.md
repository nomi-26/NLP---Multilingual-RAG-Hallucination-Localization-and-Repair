# ClaimCheck handoff - 2026-11-28

## Recovery after accidental cleanup (2026-11-29)
- Source code remains in Git. The recreated `.venv` now has the runtime dependencies from `requirements.txt` installed.
- The ignored `data/` directory was deleted. It held uploads, SQLite chat/document records, Chroma index, downloaded models, reviewed examples, and local reports. No copy was found in the Recycle Bin or nearby Downloads files. Git does not track this directory.
- `.env` was also deleted; it has been recreated from `.env.example` with local generation defaults. Any previous private key was not recovered.
- Tested: live homepage, `/api/health`, and `/api/documents` returned HTTP 200. The app is running on 127.0.0.1:8000; the current empty document list and zero Chroma chunks reflect deleted local data.
- Completed: official BGE-M3 and Qwen GGUF/runtime downloads. Health reports embedding status `ready`; local generation model file is present.
- Completed: pinned public RAGTruth and Kannada IndicXNLI download/preparation; all source/split/span checks passed. Rebuilt 100 unreviewed candidate rows and review sheet; these are new machine candidates, not recovered human labels.
- Tested: live upload of a small TXT reached `ready`, scoped retrieval returned HTTP 200, and deletion returned HTTP 200. The test upload was removed. Health now shows zero Chroma chunks.
- Blocked: private uploaded documents, 51 formerly reviewed rows, and experimental custom checkpoints were inside deleted ignored `data/` and were not found in Git, the Recycle Bin, or nearby Downloads files. These require a separate backup or re-review/retraining. Do not represent recreated public data as recovered originals.

## Custom retraining after deletion (2026-11-29)
- Completed: re-downloaded pinned XLM-R base and mT5-small; installed training dependencies. Added explicit `--allow-synthetic` training mode. The 100 regenerated candidates remain `synthetic_unreviewed`; empty `reviewed.jsonl` records zero recovered human labels.
- Completed experimental CPU runs: Kannada NLI verifier 64 steps (validation accuracy 37.5%, macro-F1 18.2%); claim verifier 180 steps (synthetic validation accuracy 43.75%, macro-F1 20.29%); localizer 128 steps (token validation accuracy 95.89%, macro-F1 32.63%); repair 96 decoder steps (validation loss 6.87, malformed smoke output). Checkpoints and metrics are in `data/checkpoints/recovery-*`.
- Tested: `tests/test_training_data.py` passed 5 tests. Two-claim real CPU diagnostic in `data/reports/recovery_custom_diagnostic.json` got only 1/2 verdicts, no error span, and no accepted repair. This is an authored diagnostic, not independent accuracy.
- At this recovery stage, no checkpoint was installed into `data/models/custom` because the diagnostic failed and the prior 51 reviewed rows were lost. The later reviewed-data import and experimental verifier review are recorded below. The complete three-model pipeline remains gated; do not set its readiness flags to bypass evaluation.

## Reviewed training and verification integration (2026-11-29)
- User confirmed personally checking the accepted CSV rows; `claude-ai-review` remains recorded as assistance. Imported 56 train and 18 validation rows with explicit confirmation; 20 test rows have no independent reviewer and remain excluded.
- Reviewed-data CPU runs: verifier 168 steps, validation macro-F1 15.9%; localizer 256 steps, validation token macro-F1 25.6%; repair 168 decoder steps, smoke output malformed. A higher verifier learning rate did not improve its score. Balanced localizer training completed 256 steps and reached 54.7% token macro-F1, but no new independent test score exists.
- Detailed validation diagnostic: verifier predicted contradicted for all 18 claims (5 supported, 6 contradicted, 7 insufficient); localizer predicted no error characters, missing 485 annotated characters. `data/reports/reviewed_validation_diagnostic.json` is validation only.
- Stopped further training at user's request. Downloaded official SciFact from the AllenAI release: 879 train and 450 validation claim/evidence pairs after excluding overlapping document sources. Insufficient pairs are derived from cited abstracts with no annotated rationale; this derivation is explicit. Raw archive checksum and source are in `data/raw/scifact/provenance.json`.
- Integrated an experimental XLM-R verifier pass with an additional local Qwen evidence recheck. The UI names both stages, retains original and reviewed text, and shows verifier flags as suggestions. A real scoped query passed in 350 seconds, but the rechecked answer was identical to the draft; no improvement claim is supported. `data/reports/hybrid_review_live.json` records the call. The three-model custom pipeline remains unvalidated.

## Colab visibility fix (2026-11-30)
- User reported 37 minutes without visible output in the notebook's NLI/claim cell. The previous full Kannada IndicXNLI train split has 392,567 rows, about 49,071 batch-8 updates before claim adaptation.
- Rebuilt notebook and `data/exports/claimcheck-colab.zip`: visible stage and 25-step progress, bounded 12,000-row NLI run (1,500 batch-8 updates), 300 validation rows, new Drive folder `verifier-nli-12k`. If a complete checkpoint exists in the old `verifier-nli` folder, the bounded run initializes its weights from it with a new optimizer. Existing Colab sessions do not update automatically; user must stop and upload the refreshed files.
- User's pasted Colab log shows the bounded NLI run reached 1,500/1,500 updates in ~30 minutes and completed validation (loss 1.0998). The notebook then crashed in `run_visible` while parsing a numeric element of the verbose metrics JSON; training itself had already written `metrics.json` and checkpoints. Fixed the parser, made the trainer print a compact final summary, and made completed jobs reuse their saved `best` checkpoint without rerunning. Rebuilt notebook and ZIP again. Claim adaptation had not started in that log.
- User copied Colab exports into `data/models/custom` on 2026-11-30. Localizer (~1.11 GB) and repair (~1.20 GB) safetensors pass format checks; verifier `model.safetensors` is 0 bytes both locally and in `C:\Users\user\Downloads\claimcheck-models.zip`. Verifier manifest records 28 full-training steps and 56 reviewed train rows, but the exported weights cannot load. All three manifests have `final_evaluation_completed=false`; 20 test rows still lack an independent reviewer. Backend readiness now rejects empty weight files. Updated Colab export cell selects a valid saved checkpoint when `best` has empty weights and refuses another broken ZIP. No Colab model was promoted or falsely marked evaluated.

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
- Colab's exported verifier ZIP contained a 0-byte weight. The valid
  `checkpoints-v2/verifier/checkpoint-28/model.safetensors` has now replaced it;
  model loading and forward pass succeeded. Do not retrain solely to repair
  the broken export.
- The Colab manifests for all three models say full training completed, but
  `final_evaluation_completed` is false. The 20 test cases have no separate
  independent reviewer. Do not mark final evaluation done or promote quality
  claims until it is actually completed.
- 20 validation reviews and 20 independent test reviews remain pending.
- Full-model training was completed by the user in free Colab and all three
  custom weights are installed. Quality evaluation remains pending.
- Exact review/upload/runtime/resume/export instructions: TRAINING_GUIDE.md.
  Full v2 recipe uses 512-token inputs and new Drive checkpoints-v2 directory.
- No improved checkpoint has passed quality evaluation. Do not promote repair-v2.

## Run / handoff
Open http://127.0.0.1:8000/ . Restart from project PowerShell:
`.\.venv\Scripts\python.exe scripts/start_local_app.py`
Source-only handoff: data/exports/claimcheck-source.zip, generated with
scripts/package_source.py. Setup: README.md. Private .env, uploads,
SQLite/Chroma, logs and .venv are ignored. Custom model archives are now
allowlisted under Git LFS as described below. Older history is in data/backups.

Earlier resumed-session verification: nine backend tests, five data/input tests, tiny real XLM-R best-checkpoint/resume test, real worker lifecycle/vector checks all passed. After restart, dashboard and health HTTP 200; actual scoped API retrieval returned two passages from the selected uploaded test corpus. The later Colab installation is described below; repair-v2 candidate remains excluded.

## 2026-11-30 checkpoint installation
- User downloaded Colab `verifier/checkpoint-28/model.safetensors` directly.
  Installed its 1,112,208,084-byte weights into `data/models/custom/verifier`;
  safetensors header has 201 tensors including classifier and XLM-R embeddings.
  PyTorch loaded the verifier and ran a real forward pass. Localizer and repair
  full-training weights were already present.
- The full custom pipeline is now technically available as *experimental* while
  independent held-out evaluation remains pending. `/api/custom/status` reports
  `ready=true`, `experimental=true` with evaluation warnings. Dashboard and API
  returned HTTP 200 after starting the local app.
- One real three-model inference completed in 45 seconds, but it classified a
  straightforward supported claim as `insufficient` (confidence 0.344) and
  returned unresolved. This is a quality failure, not a loading failure. Do not
  claim the engine is accurate or independently evaluated. No full question
  generation plus custom verification call was run in this check.
- `pytest` is not installed; `unittest` test_rag could not run because the
  optional `reportlab` test dependency is absent. Model-load, inference, status,
  and HTTP checks above ran directly instead.

## 2026-11-30 GitHub restore preparation
- `.gitignore` allows four small `data/review/` files; other data was ignored
  in the initial release-asset plan, later superseded by Git LFS below.
- Created `setup.ps1`, model packaging/restore scripts, and `model-release.json`.
  The original uncompressed release archives were later replaced by the
  compressed LFS archives listed below.
- Tested complete local archive verification and installed-model skip path;
  two fixture tests passed for extraction and path traversal rejection.
  `setup.ps1` parsed successfully, and the source ZIP includes the review
  records, setup script and release manifest. `git diff --check` found no
  whitespace errors.
- The combined `data/exports/claimcheck-models.zip` has since been replaced
  locally and its verifier entry has 1,112,208,084 bytes and 201 tensors.

## 2026-11-30 conflicting-answer UI fix
- Saved real Hindi run answered `1,248` alone to a question offering `1,248`
  or `1,284`. Its retrieved page explicitly says those totals conflict; the
  verifier marked the claim insufficient and mT5 found no accepted replacement.
  The English run named both values and correctly said there was no resolution.
- Generation prompt now directs all languages to state conflicting source values
  and abstain. A narrow post-verification rule produces a cited abstention if a
  draft still selects one value from an explicit numeric conflict. It retains
  the original draft and records the reason; it does not invent a corrected
  number or claim that mT5 made this change.
- Live UI shows the unsupported chosen number in red, the cited abstention in
  green on After Repair, and color-coded verdict cards in light/dark mode.
  Duplicate repair tabs are suppressed when no revision exists. Repair output
  now records whether no usable proposal was produced or verifier rechecking
  rejected it.
- Tested the rule against saved Hindi/English runs (Hindi abstains; English is
  preserved), three unit tests, and a browser fixture test covering answer
  changes, no duplicate tab, evidence colors, and no JS errors. Browser tests
  are UI fixtures, not evidence of live model accuracy. No new live Qwen call
  was made for this change; user will test the app.

## 2026-11-30 clone-ready model packaging
- Replaced the separate GitHub Release requirement with three compressed Git
  LFS archives under `data/exports/model-release/` (761,169,986 / 770,282,926 /
  876,442,340 bytes for verifier/localizer/repair). `.gitattributes` marks each
  as LFS; `.gitignore` allowlists only these ZIPs and the four review records.
  Other data, uploads, SQLite/Chroma, raw files, caches and secrets stay ignored.
- `model-release.json` records SHA-256 checksums; all three actual archives
  matched. `restore_one` verified each archive against the installed model
  files. Fixture extraction/path-safety tests passed (2), Python compiled, and
  `setup.ps1` parsed. `git check-attr filter` reported `lfs` for all three.
- `setup.ps1` pulls the LFS archives, restores custom models, downloads pinned
  BGE-M3/Qwen/runtime from upstream, and starts the app. README gives one clone
  and one setup command. No new full clean clone was run yet.
- **Still needed for a future clone:** commit and push `.gitattributes`, the
  three ZIPs, updated manifest, setup/docs/code. This session has not committed
  or pushed, and GitHub LFS bandwidth is finite. No paid service enabled.

## 2026-11-30 answer classification and repair gating
- `sample/question.txt` has supported, conflicting/unclear, and not-established
  question groups. A saved Hindi supported answer with `-0.8` and `-0.3` was
  previously split at decimal points into three malformed claims. Sentence
  splitting now preserves decimals and trailing citations.
- The trained verifier still gave roughly 0.344 confidence and `insufficient`
  on all three saved real drafts. A conservative evidence check now retains the
  raw `model_verdict`, promotes exact ordered values or explicitly sourced
  abstentions, and records the reason. Answerability is separate from literal
  claim correctness: supported green, conflicting amber, not established red.
  Missing evidence is called `not_established`, never falsely `contradicted`.
- Localizer and mT5 are skipped for supported claims and appropriate abstentions.
  An unresolved numeric source conflict takes the existing cited abstention
  path. Internal repair failure reasons stay in saved data but are no longer
  displayed in the evidence panel.
- Tested installed verifier on three saved real drafts and PDF passages:
  temperature difference → supported, paired observation conflict →
  insufficient, final public release approver → not established. All had
  repair `not_needed` after grounding. Four category unit tests and three
  conflict tests passed. Browser fixture test passed for five visible stages,
  answer/evidence colors, no duplicate repair tab, hidden internal repair
  failure text, and no JS errors. These are replay and fixture tests; no new
  live Qwen generation or independent held-out accuracy evaluation was run.

## 2026-11-30 code-only Git push recovery
- User's push of two unpushed commits was blocked by slow/interrupted Git LFS
  uploads; `origin/main` was at `bdbb8f3`. A soft reset moved local `main` back
  to that base while preserving all code changes and local model ZIPs.
- The three model ZIPs are now ignored and absent from the Git index. The local
  files under `data/exports/model-release/` remain available for future LFS.
  `.gitattributes` stays in source so a later force-add still uses LFS.
- `setup.ps1` and README now state that a fresh clone is code-only: dashboard
  and indexing can run, custom questions require locally restored models. This
  is a temporary distribution limitation until model assets are uploaded.
- Completed: replaced the two unpushed commits with one code-only commit, with
  no model ZIP paths or LFS objects in its tree. `git lfs prune` removed six
  unreferenced cache objects (5.9 GB); the local ZIP backups and installed
  models remain. The code-only commit is one ahead of `origin/main` and has
  not been pushed. Next command: `git push -u origin main` when DNS works.

## 2026-12-01 model distribution through Git LFS
- The initial push of three 761-876 MB LFS ZIPs ended without updating GitHub.
  The original push and retry monitor are no longer running; its old status
  line was stale. The original ZIPs remain local and ignored.
- Split the archives into 25 Git LFS parts of at most 100 MiB. Manifest format 2
  records each part's size and SHA-256, plus the original ZIP and model-file
  hashes. A future clone pulls parts, verifies and reassembles each ZIP,
  restores the models, then deletes the temporary ZIPs.
- Completed and tested: all three actual archives reassembled with matching
  hashes; three release tests passed; `setup.ps1` parsed; offline restore of
  the installed checkpoints succeeded. README and setup instructions updated.
- GitHub upload completed on 2026-12-02: `origin/main` was independently
  verified at `39b392a4562e1ebde1c9c83eb4f28a3fdcce4481`, containing 25
  LFS pointers. A clean shallow clone matched that commit, and a selected
  27,166,786-byte model part downloaded from GitHub matched the manifest SHA-256.
  The temporary clone was removed. A full 2.4 GB fresh clone and first-run
  setup were not repeated because they would download the same large assets;
  local reassembly and restore were tested above.

## 2026-12-03 project explainer
- Completed: added `explainer.md` covering current upload/chunk/retrieval flow,
  model and dataset roles, verifier/localizer/repair decisions, UI behavior,
  storage, and code-level tours of `rag.py`, `embeddings.py`, `custom_engine.py`.
- Tested: documentation links and code fences checked; live checkpoint status
  reports all three models ready with independent final evaluation still missing.
- Blocked: none for documentation. Final independent model evaluation remains
  outstanding and is described as a limitation in the explainer.
