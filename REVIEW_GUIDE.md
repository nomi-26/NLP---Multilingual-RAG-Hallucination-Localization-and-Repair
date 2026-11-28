# Review the 100 candidate cases

Open `data/review/review_sheet.csv` in Excel (UTF-8 with BOM) or VS Code. A readable
preview with proposed error spans between ⟦brackets⟧ is in
`data/review/review_preview.html`.

These are **100 candidates, not 100 human labels**. They reference public RAGTruth
passages and real RAGTruth model responses. Mutations and Kannada translations
were machine-authored. The original English evidence, original real draft, model,
response ID, and source revision are retained in `candidates.jsonl`.

Sources were assigned 60/20/20 train/validation/test cases before augmentation.
There are ten independent source groups; this is a small pilot, not enough for a
credible broad benchmark. No source crosses splits. Kannada evidence translates
the selected fact only, not the full English source. Evaluate against the exact
evidence shown in the row. A real draft's inherited label is only a proposal,
especially when evidence has been translated or shortened.

For each row:

1. Read the evidence and claim. Judge **supported**, **contradicted**, or
   **insufficient**, based only on that evidence.
2. Check the proposed highlighted error text. Supported claims should have no
   error spans. For a wrong number, mark only the wrong number when possible.
3. Check the minimal correction. If the evidence cannot establish a replacement,
   leave the correction blank: the repair target will be `UNRESOLVED`.
4. Set `reviewer_decision` to `accept` if every proposed field is correct; `edit`
   to supply corrected labels/spans/correction; or `reject` to exclude the case.
5. `reviewer_id` is optional; you may leave it blank. Test rows
   need a different, independent reviewer who did not prepare labels or tune the
   model. That reviewer sets `independent_review` to `true` after reviewing.

Example: the evidence gives the Hayward shop's number as `(510) 889-8690`, but the
claim gives `(510) 889-0000`. The proposed verdict is `contradicted`; the wrong
number is highlighted and the proposed correction restores `8690`. If all of
that matches the evidence, enter `accept`. Leave reviewed
override fields blank. This is an illustration, not a completed review.

For `edit`, enter `reviewed_verdict` and `reviewed_spans_json`, for example
`[{"start":43,"end":57,"text":"(510) 889-0000"}]` **only if those positions match
your actual row**. Offsets are zero-based Unicode characters with exclusive end;
the importer rejects mismatches. Use `[]` for no spans. Enter the full minimally
corrected claim in `reviewed_correction`; leave blank for unresolved. Do not edit
claim/evidence/source/split columns in place because that invalidates provenance.

Then run in the project PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe .\scripts\import_reviewed.py
```

Success: it prints the number imported and writes `data/review/reviewed.jsonl`.
Pending/rejected rows are excluded. Full claim adaptation and repair training
refuse to proceed without reviewed data; smoke tests may use candidate pairs but
are explicitly labeled `unreviewed_SMOKE_ONLY`. Full localizer training needs
reviewed Kannada span examples. Do not call candidate-only scores final accuracy.
