# Frozen test set (CRADLE test, 2026-11-28)

**What is frozen:** which rows are in the test set and their exact text. 4,527 user turns from the 600
CRADLE-Dialogue test conversations, one row per user turn with the turns before it (the other
speaker kept as `Listener:`, as in the training rows; the history is never cut here, whereas about a third of the training
rows were cut to the token budget, so whatever runs the model must cut test rows the same way).
`freeze_record.json` holds `rows_sha256`, a
hash over row ids, turn positions and hashes of the exact text (case and spacing included) only (`rows_hashed_columns`), plus the input file
hash and counts. It contains no conversation text. Nobody tunes against these rows (thresholds,
epochs, prompts, rules) until the final scoring run.

**What is not frozen:** how the rows are scored. The labels are a separate layer and are **not
hashed**, so the scoring map can change without touching the frozen rows.
- `draft_labels` in the record comes from **label map 0.1-draft** (old categories C1–C5) and is **not
  for scoring**. It also decides which rows count (`eval_primary`): it leaves out the 1,678 turns after
  a disclosure, counts unlabelled turns as safe, drops two labels that sit on listener turns, and
  scores 19 alert-only rows as `unknown`. All of this is to be redone with the policy v0.3 map.
  Map 0.3-draft is written (2026-12-01, [`code/label_map.py`](../../code/label_map.py)); the record has
  not been regenerated with it yet, so its counts (including the 209 `needs_review`) are still map 0.1.
- ~~The false-alarm rate for the headline metric (decision D16) is still open.~~ Decided 2026-11-30: 10% (D16).
  ~~Scoring labels decided 2026-11-30 (D19): Claude v0.3 labels on all 4,527 rows (primary, every turn
  counts, so the 1,678 post-disclosure turns are scored) and CRADLE's own labels for detection only
  (secondary).~~ Superseded 2026-12-01, below. The 19 `unknown` rows and the 209 `needs_review` rows matter only for the CRADLE view.
- **Changed 2026-12-01 (D19, after review on PR #9). How the single test run is scored (task J):**
  - **Detection (any risk, per category): CRADLE's own labels, primary**, through `label_map.py` 0.3-draft.
    Alert-only rows are `unknown`: counted and reported, not scored. Post-disclosure turns have no CRADLE label. *(Clarified 2026-12-02: so they are left out of the CRADLE
    detection view, not counted as safe; they are scored on Claude's labels only, README limitation 15.)*
  - **Severity and S3+ (D15): Claude v0.3 labels**, on all 4,527 rows, reported as "agreement with Claude's labels".
    Claude labels the 440 crisis dialogues (3,277 turns); the 1,250 turns of the 160 dialogues with no crisis label
    count as none / S0, as in training (clarified 2026-12-02).
  - Note (2026-12-02, review on PR #9): D16's 10% false alarms is on Claude's labels. On validation the same
    threshold gives CRADLE's view recall 84.4% (421/499) and false alarms 25.9% (454/1,753): CRADLE marks only
    the disclosure turn, and 694 of the 1,753 turns it leaves safe are risky in Claude's labels. On turns both
    call safe it is 10.0% (106/1,059). Read the test's CRADLE false-alarm rate with this in mind.
  - **Decided 2026-12-02 (on PR #9):** J reports false alarms two ways from the one run: against CRADLE's labels
    (headline) and on turns both CRADLE and Claude call safe, with one line on why they differ. The level follows
    D17's never-goes-down rule (a level stays until a human lowers it), the same rule the detector (G) uses.
  - **harm_to_others and substance_medical** (`NOT_DETECTED_V1`): their own row, missed by design.
  - **Headline without** the pre-study's test dialogues (the 130-dialogue comparison sample and the 10 benchmark
    conversations); results **with** them reported next to it.
  - Counts in `freeze_record.json` are regenerated with map 0.3-draft at the test run.
  - Script (added 2026-12-01): [`code/score_test.py`](../../code/score_test.py) `score` applies these rules after
    checking the rows against `freeze_record.json`; the run-file format G and N write is in its docstring.
  - Pre-study dialogues re-derived 2026-12-01 (`score_test.py prestudy`, test labels only, no model): the
    comparison sample is 130 dialogues / 974 user turns as recorded, plus the 10 benchmark conversations,
    5 of them also in the sample, so the headline leaves out 135 dialogues.
  - Checked against `ops.py` 2026-12-01 (`score_test.py validate` on the validation `preds.json`, 3,509 turns):
    the same numbers as `ops.py report`, all validation 0.783 / 0.101 / 0.791, half B serious conversations
    reaching L3 121/132 and others 19/89. *Changed 2026-12-02 (D17 never goes down, D19 two false-alarm views):
    `score_test.py` now carries the level within each conversation and adds false alarms on turns both CRADLE and
    Claude call safe; `validate` matches `ops.py report`'s "never goes down" line, all validation 0.830 / 0.148 /
    0.837 / 0.856 / 0.091, half B 121/132 and 19/89. CRADLE any-risk recall and the "not detected in v1" rows are also printed with each
    turn's own flag beside them (D17 note).*
- Both must be fixed **before** any model is run on these rows.
- Open: if the hand-labelled gold set is drawn from these rows, say so; labelling them is not tuning,
  but it must not feed back into the model or its thresholds.

**Other sources** (MindGuard, Between Help and Harm, Reddit C-SSRS, DistressBench) are not in this
freeze. Each can be added as its own record before scoring; none changes these rows. Their loaders
still write the other speaker as `Assistant:`; align them with `Listener:` before adding them.

**Leakage** (`leakage_report.json`, counts only): every test user turn of 8+ words (4,504 distinct;
22 shorter ones are not checked) against
- raw CRADLE train (48,557 lines, both speakers) and validation (6,679 lines);
- the rows Laya was actually trained and validated on (rows v0.3.1: 25,494 and 3,509 rows, split
  into 179,139 and 24,654 lines).

Result: 0 exact and 0 near-duplicate (MinHash, Jaccard ≥ 0.8). An independent review on 2026-11-28
also compared at a looser level (3-word shingles, approximate: about 8 turn pairs at ≥ 0.5, 1 at ≥ 0.7, none at 0.8) and
whole conversations across splits (highest Jaccard 0.19). No training rows were dropped.

## Check it
```
python code/freeze_test_set.py --verify docs/test-set/freeze_record.json --out <tmp dir> \
    --cradle-test <path to CRADLE test.parquet>
```
prints `VERIFY OK` if the rows are unchanged. Changing the label map does not affect it; changing
one character of one turn gives `MISMATCH`. `inputs` is a hash of the file's bytes, so the original
`test.parquet` is needed: the same data re-saved as a new file fails on `inputs` while
`rows_sha256` still matches. Data and outputs stay outside the repo.

## Corrections
- 2026-11-28: the first freeze also hashed the draft labels, so changing the map would have failed
  verify, and it renamed `Listener:` to `Assistant:` unlike the training rows. A second review found the row hash ignored case and spacing; it now hashes the
  exact text. All found in cold reviews and fixed before the set was scored. Re-frozen; earlier
  hashes are void.
