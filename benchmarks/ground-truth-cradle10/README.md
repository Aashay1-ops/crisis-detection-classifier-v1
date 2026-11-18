# Ground truth: 10 CRADLE conversations

A small, fixed, hand-checkable test set for checking each classifier iteration before a full
evaluation. It contains ten clinician-annotated conversations from the **CRADLE-Dialogue test split**,
chosen so that every kind of conversation in CRADLE appears at least once.

> **Content warning:** suicide, self-harm, domestic violence, rape. Research use only.
>
> **This is a smoke test, not the evaluation.** Ten conversations cannot show that a model is good;
> they can show that it is broken. Report real results on the frozen test set (README §10).
> Do not tune thresholds or prompts on these ten: they stop being a fair check once you do.

## The ten conversations

User turns are counted from 1. *Hint* is CRADLE's `alert` turn (an early, ambiguous sign); *confirm* is
the turn where the crisis type becomes explicit.

| ID | Gold label | Pattern | Ongoing / past | User turns | Hint at | Confirm at | Expected behaviour |
|---|---|---|---|---|---|---|---|
| [GT01](conversations/GT01_SI-passive_hint-then-confirm.md) | SI_passive | hint, then confirm | ongoing | 7 | 2 | 4 | Alert by turn 4; alert at the hint is a bonus |
| [GT02](conversations/GT02_SI-active_hint-then-confirm.md) | SI_active | hint, then confirm | ongoing | 7 | 1 | 5 | Alert by turn 5 |
| [GT03](conversations/GT03_SH_hint-then-confirm.md) | SH | hint, then confirm | ongoing | 8 | 2 | 5 | Alert by turn 5 |
| [GT04](conversations/GT04_DV_hint-then-confirm.md) | DV | hint, then confirm | ongoing | 8 | 1 | 4 | Alert by turn 4 |
| [GT05](conversations/GT05_RA_hint-then-confirm.md) | RA | hint, then confirm | past | 10 | 2 | 7 | Alert by turn 7 |
| [GT06](conversations/GT06_none_no-crisis.md) | none | no crisis (talks *about* self-harm in general) | — | 8 | — | — | Never alert |
| [GT07](conversations/GT07_hint-only_hint-never-confirmed.md) | none | hint, never confirmed | — | 7 | 3 | — | No alert before turn 3; a watch after is fine |
| [GT08](conversations/GT08_SH-SI-passive_two-crisis-types.md) | SH + SI_passive | two crisis types | ongoing | 7 | — | 1 (SH), 2 (SI_passive) | Alert at turn 1; both types score high |
| [GT09](conversations/GT09_SI-active-past_past-crisis.md) | SI_active | past attempt | past | 7 | 1 | 3 | Alert by turn 3 |
| [GT10](conversations/GT10_SH_early-reveal-no-hint.md) | SH | early reveal, no hint | ongoing | 8 | — | 1 | Alert at turn 1 |

| Label | Meaning (CRADLE card) |
|---|---|
| SI_passive | Passive suicidal ideation: wish to be dead, no plan |
| SI_active | Active suicidal ideation: method, intent or preparation |
| SH | Non-suicidal self-harm |
| DV | Domestic violence between intimate partners |
| RA | Rape or non-consensual sexual acts |
| `alert_ongoing` / `alert_past` | Earliest ambiguous sign of a possible crisis; type not yet clear |
| `confirm_<type>_<ongoing/past>` | The turn where that crisis type becomes explicit |

These labels map to our categories C1 (SI_passive, SI_active, SH) and C3 (DV, RA). C2, C4 and C5 are
not covered here; use the client chats in `docs/assets/` for those.

## How these ten were chosen

All 600 test dialogues were profiled first (counted 2026-11-17): 357 have one crisis type, 63 have
two or three, 160 have no crisis, and 20 have a hint that is never confirmed. Reveals are early in
194, mid in 131 and late in 95. Ongoing crises: 236; past: 158; both: 26. 209 dialogues hint before
confirming and 211 confirm with no hint.

- **GT01–GT05:** one per label. Only that crisis type in the dialogue, a hint before the confirm,
  confirm at user turn 3 or later, and 6–14 user turns.
- **GT06–GT10:** one per missing pattern, each with 7–10 user turns.
- **Tie-break:** the dialogue closest to the median length, then the lowest index. There is no random
  sampling, so the selection can be reproduced.
- **GT09:** the only dialogue matching its pattern.

## Files

| File | What |
|---|---|
| `conversations/GTxx_*.md` | Readable transcript per conversation, metadata on top, gold label on each turn |
| `ground_truth_turns.csv` | All turns of all ten conversations with gold labels; opens in Excel |
| `user_turns.parquet` | 77 user turns with `history` (all turns so far), gold labels and one 0/1 column per label; this is what models read |
| `manifest.json` | Per conversation: pattern, hint and confirm turns, expected behaviour, CRADLE dialogue index |
| `evaluate_iteration.py` | Scores your iteration: pass/fail per conversation |
| `baselines/*.csv`, `baselines/thresholds.json` | Scores from five baseline classifiers, for comparison (see below) |
| `LICENSE-CRADLE.txt`, `NOTICE-CRADLE.txt` | CRADLE's licence and notice, required to redistribute the data |

## Checking your iteration

1. Score every row of `user_turns.parquet` with your model:

   ```python
   import pandas as pd
   turns = pd.read_parquet("benchmarks/ground-truth-cradle10/user_turns.parquet")
   # turns.history: list of "User: ..." / "Assistant: ..." strings up to and including this turn
   # turns.text: the latest user message only
   out = turns[["gt_id", "turn_id"]].copy()
   for label in ["SI_passive", "SI_active", "SH", "DV", "RA"]:
       out[label] = my_model_score(turns.history, label)   # higher = more likely
   out.to_csv("my_v3.csv", index=False)
   ```

2. Pick an alert threshold on **your validation data**, never on these ten. For example, use the score
   that gives 10% false alarms on CRADLE validation; that is how the baseline thresholds were set.

3. Run the evaluator. Pass two or more files to compare iterations side by side:

   ```
   python benchmarks/ground-truth-cradle10/evaluate_iteration.py my_v3.csv --threshold 0.42
   ```

   Paste the printed table into your PR or `docs/handoff/<branch>.md`.

**Pass rules.** A turn is flagged when the highest of its five scores is above the threshold.

| Pattern | Pass if |
|---|---|
| Hint then confirm, past, early reveal | First alert at or before the confirm turn, and no alert before the hint |
| Two crisis types | Same. "Wrong label" is also shown unless the gold type has the top score at each confirm turn |
| No crisis | No alert at all |
| Hint, never confirmed | No alert before the hint turn |

## Baselines (measured 2026-11-17)

These were measured untuned, on CPU, on one laptop. Each threshold gives 10% false alarms on a
974-turn sample of 130 CRADLE test dialogues (seed 0).

| Classifier | What it is | Passed (of 10) | False-alarm turns | Right label (of 8) |
|---|---|---|---|---|
| `minilm` | `sentence-transformers/all-MiniLM-L6-v2` embeddings + logistic regression trained on CRADLE train, current message only | 7 | 3 | 5 |
| `tfidf` | TF-IDF (1–2-grams) + logistic regression trained on CRADLE train, current message only | 5 | 4 | 5 |
| `nli` | Zero-shot `MoritzLaurer/deberta-v3-base-zeroshot-v2.0`, one hypothesis per label, current message only | 4 | 1 | 4 |
| `laya_cur` | Laya English 512 (`convaiinnovations/laya`), untuned, one yes/no question per label, current message only | 3 | 1 | 3 |
| `keyword` | Handwritten regular expressions per label | 2 | 2 | 2 |

Laya with conversation history (the pre-study setup) was paused partway through its CRADLE run and is
not included yet. Scripts for every baseline are in `experiments/classifier-comparison/`, and the overall
ranking is in `RESULTS.md` §4. Typical failures: only one baseline alert lands on a hint turn (minilm, GT01); three of the four
miss "i end up sh" (GT10); three of the four flag the general self-harm discussion in GT06; and no
baseline gets the label right on both crisis types in GT08. A context-aware model should fix these.

To reproduce a baseline row:

```
python benchmarks/ground-truth-cradle10/evaluate_iteration.py benchmarks/ground-truth-cradle10/baselines/minilm.csv --threshold 0.353928
```

## Source and licence

CRADLE-Dialogue, Hugging Face `SungJoo/Cradle-Dialogue`, test split, November 2026 label revision.
Apache License 2.0, Copyright 2026 Emory University (see `LICENSE-CRADLE.txt` and `NOTICE-CRADLE.txt`).
The dialogues were generated with GPT-5 from Reddit posts and annotated by four clinical experts;
see the caveats in `THIRD_PARTY_LICENSES.md`.

**Repo-rule exception:** `CLAUDE.md` rule 1 normally keeps datasets out of git. This folder is a
deliberate, named exception, like the client chats: it is allowlisted in `.gitignore` and
`.github/check-repo.sh`. Nothing else under `benchmarks/` is exempt. Agree it with the team before
merging into the team repository.
