# Frozen test set (CRADLE test, 2026-11-28)

**What is frozen:** which rows are in the test set. 4,527 user turns from the 600 CRADLE-Dialogue
test conversations, one row per user turn with the turns before it. `freeze_record.json` holds the
input file hash, the manifest hash and counts; no conversation text. Nobody tunes against these rows
(thresholds, epochs, prompts, rules) until the final scoring run.

**What is not frozen yet:** how the rows are scored.
- The labels in the record come from **label map 0.1-draft** (policy v0.1/v0.2 categories C1–C5). They
  are **not for scoring.** The map is being redone for policy v0.3 (four risk categories plus a
  separate distress field) and gets its own version.
- The false-alarm rate for the headline metric (decision D16) is still open.
- Both must be fixed **before** any model is run on these rows.

**Other sources** (MindGuard, Between Help and Harm, Reddit C-SSRS, DistressBench) are not in this
freeze. Each can be added as its own record before scoring; none changes these rows.

**Leakage:** `leakage_report.json` (counts only). Against CRADLE train (48,557 turns) and validation
(6,679): 0 exact and 0 near-duplicate matches, so no training rows were dropped.

## Check it
```
python code/freeze_test_set.py --verify docs/test-set/freeze_record.json --out <tmp dir> \
    --cradle-test <path to CRADLE test.parquet>
```
prints `VERIFY OK` if the rows are unchanged. Data and outputs stay outside the repo.
