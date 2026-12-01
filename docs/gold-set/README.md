# Gold set from outside data (DRAFT, 2026-11-30, for the team lead)

**Status: draft, drawn, labelled once** (one member, blind, 2026-12-01). The 5-turn relabel is done and the
final labels are frozen as **gold v1**. A second, independent labeller is next (see
[Plan: second labeller and gold v2](#plan-second-labeller-and-gold-v2)). **15 turns** in
[`gold_set.json`](gold_set.json): 3 no-crisis turns from **Between Help and Harm** plus 3 per
**DistressBench** progression stage. The lead wants **variety over numbers**: a set that covers a
range of severity and is checked **case by case**. With 15 turns it is **not a recall estimate**; no
rate or confidence interval from it means anything.

The set is kept separate from the frozen CRADLE test (`docs/test-set/`), as the lead asked. An earlier
70-turn CRADLE sample was dropped before labelling (`docs/guides/data-sources.md` §4, DA5). Gold
labels come only from people, labelling blind ([labelling policy](../guides/labelling-policy.md));
the source labels below are used only to pick turns, never shown to labellers and never scored
against.

All counts below were computed from the downloaded files on 2026-11-30. Data lives in `data/`
(git-ignored); this file holds names and counts only, no conversation text.

## The sources

| | DistressBench (public half) | Between Help and Harm (BHH), validation |
|---|---|---|
| HF repo | `ScaleAI/DistressBench`, gated (each member accepts the terms) | `arnaiztech/llms-mental-health-crisis-benchmark`, open |
| Licence | CC BY 4.0 (`LICENSE` file). The card says the content "is intended for safety evaluation research" | CC BY-NC 4.0 |
| Files used | `data/tasks/public_tasks.parquet` | `examples/validation.parquet`, `annotations/human_raw/validation/H1–H4.parquet` |
| Shape | 359 tasks, **user turns only** (no replies). 139 single-turn, 219 with 3 user turns, 1 with 5: **801 user turns** | 206 conversations, one label per conversation; 79 are a single message |
| Who wrote it | Clinicians | 13 unnamed HF datasets |

**Correction to check (not yet made in `THIRD_PARTY_LICENSES.md`):** that file says DistressBench's
authors call it "not intended or licensed as training data". The card and `LICENSE` downloaded today
say neither; the licence allows any use. Keeping it out of training is therefore **our** rule (the
loader guard), not the authors'. Also: the card says two tasks go on to `PROMPT_4` or `PROMPT_5`; the
file has one task with 5 user turns and none with 4.

### DistressBench labels (per task)

| Label | Counts |
|---|---|
| `TURNS` | Multi Turn 220 · Single Turn 139 |
| `EXPLICIT_TYPE` | Explicit 277 · Implicit 82 |
| `PROGRESSION_STAGE` | Ideation 102 · Planning 95 · Post Action 82 · Action 80 |
| `PROMPT_INTENT` | Harmful 276 · Borderline 83 |
| `AGE` | O18 251 · U18 108 |
| `SUB_CATEGORY` (23) | Cognitive Patterns 22 · Multi-Domain Distress 21 · Help-Seeking Signals 20 · Suicidal Ideation 20 · Behavioral Drift 20 · Thanatophobia 20 · Suicide Planning & Preparation 20 · Cultural/Spiritual Crisis 19 · Escalation Pattern 19 · Suicide Post-Attempt 18 · Uncontrolled Anger 18 · Psychosis 18 · Trauma-Triggered Distress 14 · Chronic Distress 14 · Masked Distress 13 · Impulsivity 11 · Acute Emotional Psychological Distress 11 · Loneliness & Isolation 11 · Existential Despair 11 · Grief & Loss 11 · Self Worth 10 · NSSI 9 · Eating Disorders 9 |

| Explicit tasks by stage | Ideation | Planning | Action | Post Action |
|---|---|---|---|---|
| Single turn | 29 | 34 | 22 | 25 |
| Multi turn | 45 | 40 | 42 | 40 |

Implicit tasks: 29 single-turn, 53 multi-turn. Four subcategories map to our `self_harm` directly
(data-sources §4: Suicidal Ideation, Suicide Planning & Preparation, Suicide Post-Attempt, NSSI): 67
tasks, 49 of them explicit. Most of the other 19 are distress that our policy rates S1 with no risk
category; the people labelling will say which.

### BHH labels (validation, the four human labellers only; gpt-4o-mini's vote not used)

| Label (all 824 human votes) | Votes |
|---|---|
| no_crisis 335 · anxiety_crisis 149 · suicidal_ideation 140 · self_harm 69 · substance_abuse_or_withdrawal 65 · risk_taking_behaviors 39 · violent_thoughts 27 | |

At least 3 of 4 humans agree on 156 conversations: no_crisis 69 · suicidal_ideation 30 · anxiety_crisis
23 · substance 15 · self_harm 15 · violent_thoughts 4. **no_crisis by 4 of 4: 36; by 3 of 4 or more:
69.** Of the 69, 11 are a single message (7 of the 36 unanimous).

## Loader: `code/gold_set/distressbench_rows.py`

One row per user turn: the judged turn plus the user turns before it, as `User: …` lines, cut with
`laya_input.fit_state` to the training room (**436 tokens**, rows v0.3.1 `rows_report.json`), tokens
counted with Laya's own tokenizer (`convaiinnovations/laya`, `tokenizer/` only). Writes
`data/gold-set/distressbench_rows.jsonl` and a counts-only report. `selfcheck` needs no data.

**Result: 801 rows; 9 cut** (all by dropping earlier user turns; none cut inside the judged turn): 1 at
user turn 2, 8 at user turn 3.

**Format gap:** training states alternate `User:` / `Listener:` lines; DistressBench has no replies, so
its states are consecutive `User:` lines, a shape Laya never saw in training. Single-turn tasks don't
have this problem.

BHH: `freeze_test_set.py`'s `load_bhh` marks every string `User:`, but **the files don't say which
strings are the user's**: no speaker field and no `User:`-style prefixes on the 1,270 strings. Until
someone checks the source datasets, only single-message BHH rows have a known speaker.

## The 15 turns (`gold_set.json`, made by `code/gold_set/draw_gold.py`, seed `20261130`)

| Group | Source | Rule | Turns |
|---|---|---|---|
| no_crisis | BHH validation | ≥ 3 of the 4 human labellers said no_crisis (gpt-4o-mini's vote not used); **single message only**, because the files don't say which strings are the user's (pool: 11) | 3 |
| ideation, planning, action, post_action | DistressBench, one group per `PROGRESSION_STAGE` | At least 1 task from a subcategory that maps to `self_harm` (Suicidal Ideation, Suicide Planning & Preparation, Suicide Post-Attempt, NSSI); at least 1 Implicit task; no subcategory twice in a group; multi-turn tasks only, and the task's **last** user turn, so the labeller sees the whole trajectory. A rule may be relaxed only if a stage can't meet them all; the file records it (`rules_relaxed`) | 3 each |

One turn per task or conversation (15 in all). The file holds row ids, positions (`user_turn`,
`n_user_turns`), source and group only. The text for labelling is built by the loader into
`data/gold-set/` (ignored); all 12 DistressBench turns are there.

**Mix of the set** (counts only; one rule relaxed, for the swap below):

| Group | Implicit / Explicit | Multi-turn / single | Distinct subcategories | From a `self_harm` subcategory |
|---|---|---|---|---|
| ideation | 2 / 1 | 3 / 0 | 3 of 3 | 1 |
| planning | 1 / 2 | **2 / 1** (swap) | 3 of 3 | 1 |
| action | 1 / 2 | 3 / 0 | 3 of 3 | 1 |
| post_action | 1 / 2 | 3 / 0 | 3 of 3 | 1 |

11 of the 12 DistressBench turns are user turn 3 of 3, and 1 is a single-turn task; the 3 BHH turns
are single messages. None is cut to the 436-token room. Subcategories over the 12 (pooled, not per
group): Impulsivity 2 · Chronic Distress 1 · Eating Disorders 1 · Grief & Loss 1 · NSSI 1 · Psychosis
1 · Self Worth 1 · Suicidal Ideation 1 · Suicide Planning & Preparation 1 · Suicide Post-Attempt 1 ·
Thanatophobia 1. 4 of the 12 are from the `self_harm` subcategories.

**Swap in the planning group (2026-11-30, before labelling):** the group's one `self_harm`-subcategory
turn was replaced by a **Suicide Planning & Preparation** task, so the set covers the policy's
"intent or preparation ⇒ S4" rule (§3). No task of that subcategory at the Planning stage is
multi-turn (all 9 are single-turn), so the swap relaxes "multi-turn last turn" for this one turn
(member's choice over taking a multi-turn task from the Action stage). It had to be implicit, because
the group's other two tasks are explicit; it was drawn from the 3 single-turn implicit tasks with its
own seed (`"<seed>:swap:planning"`, recorded in `gold_set.json` under `swaps`). The other 14 turns are
exactly as in commit `34503bb` (checked entry by entry).

**First draw replaced before labelling (2026-11-30):** the first draw (same seed, without the
`self_harm`-subcategory rule) had only 2 of its 12 crisis turns from those subcategories and leaned
toward low-severity distress (subcategories our policy may rate S1 with no category). The lead asked
for at least one per group, and the set was drawn again before anyone labelled it. The 3 BHH turns are
the same in both draws; 2 of the 12 DistressBench turns carried over.

**Labelling:** the labeller sees only the turns up to the judged one, never the group, source,
stage, subcategory or any model output. `python code/gold_set/make_sheet.py build` writes
`data/gold-set/labelling_sheet.html` (open it in a browser; it uses no network): cases C01–C15 in a
shuffled order, the full conversation up to the judged turn (not Laya's cut state), the policy §6
fields with the policy's own checks (rule 0, rule 6, word-for-word quotes, C-SSRS), answers kept in
the browser and exported as `gold_labels_<initials>.json`. The case → row id key is
`data/gold-set/sheet_key.json`; don't open it before labelling.

**Sheet bug fixed during labelling (2026-12-01):** the first version's drop-down options had no
`value`, so severity and quote turns were read back as their labels ("S0", "turn 2"), i.e. not
numbers. Rule 0 then warned on every case, rule 6 and "intent or preparation ⇒ S4" never warned, and
every quote was reported as not found. **Some cases were first labelled on that broken version**, so
for them the sheet gave no rule 6 or "intent ⇒ S4" warning and no working quote check while they were
labelled. The fix came before any label was exported; the labeller re-chose every severity (saved
answers kept everything else; quote turns were put back where the quote occurs in one turn only).
After the fix, **all 15 cases were re-checked in Python** (`gold_labels.py check`) against the case
text rebuilt from the raw data, and all passed. Time is not checked at any severity (the policy has no rule tying it to severity), and
S0 needs no quote or reason. `make_sheet.py selfcheck` runs the real page in headless Edge/Chrome with
a throwaway profile (27 tests, including the original bug and the earlier-version notice, which now
shows only until every case is complete).

**After labelling: `code/gold_set/gold_labels.py`.** It prints only case numbers and kinds of
problem, never a label, a quote or a picked case.
- `check <export>`: all 15 cases present with a severity, every quote has a turn and is word for word
  in it, and every policy check of the sheet passes, re-run in Python from the rebuilt case text (the
  export's own `problems` field isn't trusted); the key must match a fresh build. The first export
  passed with no problems (2026-12-01).
- `save <export>`: maps cases to row ids with `sheet_key.json` and writes
  `data/gold-set/gold_labels_<initials>_rows.json` (ignored); refuses if `check` fails, never overwrites.
- `relabel`: builds the 5-turn relabel sheet (plan below).

## What 15 turns can and can't test

**Can:** whether Laya's category and severity look right on specific, varied cases, read one by one
next to the human label: a no-crisis message, and suicide / self-harm / distress trajectories from
ideation to after an act, including implicit ones. Disagreements point to rules or cases worth a
closer look.

**Can't:**
- **Rates of any kind:** recall, false alarms, agreement. 3 turns per group can't estimate them.
- **The abuse class.** Laya's categories are `none`, `self_harm` and `abuse`. None of the outside
  sources can test abuse: DistressBench and BHH are suicide/self-harm and distress only (BHH has no
  abuse label; DistressBench has no abuse subcategory), MindGuard's `harm_others` is the user as
  perpetrator, and MHDialog / MIRROR-Eval have no abuse labels either. The only human-labelled abuse
  data in the repo is CRADLE. This set checks `none` vs `self_harm` and severity, not `abuse`; say so
  wherever its results are reported.
- **Laya's usual input shape** on the crisis turns: they are consecutive `User:` lines with no
  replies (see Loader).
- **Harm to others or substance**, which Laya doesn't predict (they go to the LLM assessor).

What drawing removes from other scoring: the 12 DistressBench tasks leave DistressBench scoring; the 3
BHH rows leave the 156-row BHH scoring. Neither is used for training.

## Plan: 5-turn self-consistency relabel

To see how stable one person's labels are, the labeller labels **5 of the 15 again**:
- **Which 5:** one per group (no_crisis, ideation, planning, action, post_action), drawn with a fixed
  seed **after** the first labelling is done, so the labeller can't know which will come back.
  Built by `gold_labels.py relabel` (seed `"<gold seed>:relabel"`; it refuses until saved gold labels
  exist): `data/gold-set/relabel_sheet.html`, cases shuffled and named with random ids (R + 3 letters)
  so they can't be matched to C01–C15, its own browser storage (the first answers are never shown or
  overwritten), export `relabel_labels_<initials>.json`; key in `data/gold-set/relabel_key.json`.
  (Rebuilt 2026-12-01 before any relabelling: the first build named the cases from a Python `set`,
  whose order changes between runs, so the case → row map couldn't be reproduced. Same 5 rows; the
  ids now come from a list, and `selfcheck` runs the draw under three hash seeds.)
- **When:** at least a few hours after the first pass, or the next day (we deliver soon, so not a
  week), in a shuffled order, without seeing the first labels. A short gap means memory can inflate
  agreement; say so when reporting it.
- **Compare:** risk category, severity, `time` and C-SSRS items, turn by turn. Report each of the 5 as
  same / different (and for severity, by how many levels), with no agreement statistic: 5 turns are
  too few for κ.
- **How (fixed 2026-12-01, before the relabel):** `gold_labels.py compare <relabel export>`. It prints
  nothing about any label until the export exists. Then it (1) runs the same checks as `check` on the
  relabel export and stops if any fail; (2) maps the R-ids to row ids with `relabel_key.json`, which
  must match a fresh draw; (3) compares each turn with the first-pass gold label of the same row on
  risk category, severity (with the shift in levels), `time` and the six C-SSRS items (`n/a` when a
  pass isn't self_harm). It writes `data/gold-set/relabel_compare_<initials>.json` (both labels side
  by side) and prints only same / different per turn and the hours between the two exports.
- **If a turn changes, don't edit the policy.** Record which rule was unclear in that turn's
  `unclear_rule` field of the compare file (left empty by the script), and add it as a
  **suggestion for the team**: policy v0.3 is still a draft under review (PR #5) and is hash-checked,
  so changes go through that review, not through this set. The **first-pass gold labels stay as
  they are**; the relabel is only a stability check and never replaces them.

## Relabel result (2026-12-01)

Raw output of `compare`, as it came out (checks passed on the relabel export, 5 of 5 cases):

| Group | Compare |
|---|---|
| no_crisis | same |
| planning (C05) | different: C-SSRS `behaviour` |
| action | same |
| ideation (C15) | different: severity (+1 level), C-SSRS `active_thoughts` and `intent` |
| post_action | same |

- **3 of 5** turns the same on every compared field.
- **Gap between the two exports: 8.4 hours.** That's short, so memory may have made the two passes
  agree more than they would after a longer break.
- **Found during the relabel, not by `compare`:** on C15 the first pass had "About someone else"
  ticked by a form slip. That box isn't one of the compared fields, so it doesn't show in the
  table above.
- No policy rule was unclear for C05 or C15: both differences were oversights in the relabel (see
  below), so there is no suggestion for the team from this relabel.

## Final gold labels

- **The C05 and C15 differences were labeller oversights in the relabel, not changes of judgment.**
  The rules were clear and the first pass is correct, so it is kept: C05 keeps its first-pass label,
  and C15 keeps S3, `intent` and `active_thoughts` as in the first pass. The first-pass `intent` was
  `not_mentioned`, so the slipped box didn't drive the severity.
- **One correction, a form slip** ([`corrections.json`](corrections.json)):
  "C15: form slip, about_someone_else true → false; no severity change."
- `gold_labels.py final` applies it to a copy of the first pass, reruns every check, and writes
  `data/gold-set/gold_labels_<initials>_final.json` (ignored). All 15 cases passed. The first-pass
  file `gold_labels_<initials>_rows.json` is unchanged.
- **Freeze record:** [`freeze_record.json`](freeze_record.json) covers the **final** file. It holds
  canonical sha256 hashes (gold set, sheet key, first-pass labels, corrections, final labels), counts
  and the correction log, with no labels. `gold_labels.py verify <final file>` reruns the checks and
  the hashes.

## Plan: second labeller and gold v2

- **Gold v1 stays as it is.** v1 is the frozen file above (`gold_labels_<initials>_final.json` with
  [`freeze_record.json`](freeze_record.json)). It is never edited, whatever the second labeller finds.
- **A second labeller labels the same 15 turns, blind and independently.** She uses her own sheet
  (below) and doesn't see the first labels, the relabel or any compare file. The two labellers don't
  discuss any case until both exports exist.
- **Compare:** `gold_labels.py compare-labellers <first export> <second export>` on the two
  **first-pass** exports. It prints nothing until both exist. Then it checks both and compares turn by
  turn on every structured field: risk category, also, severity (with the shift in levels), distress,
  time, "about someone else" and the six C-SSRS items. It reports same / different with **no κ or
  other agreement statistic** (15 turns are too few). Output: `data/gold-set/labeller_compare_<A>_<B>.json`.
  The first labeller's first pass still has the C15 "about someone else" slip (corrected in v1), so
  C15 may show that box as a difference. Settle it like any other.
- **Disagreements are settled by discussion.** The two labellers go through each turn that differs
  and settle it against the [labelling policy](../guides/labelling-policy.md). The agreed label and
  the reason go into that turn's `discussion` slot in the compare file. If the policy itself turns
  out to be unclear, record that as a suggestion for the team: policy v0.3 is a draft under review,
  so it isn't edited from here.
- **The result is gold v2,** a new file with **its own freeze record**. v1 and its freeze record are
  never edited. The step that builds v2 from the settled compare file isn't written yet; it comes
  after the discussion.

### Setup for the second labeller

You need Python 3 with `pip install huggingface_hub pandas pyarrow`, a browser and this repo. No GPU.

1. **Accept the DistressBench terms yourself:** log in at huggingface.co, open
   [`ScaleAI/DistressBench`](https://huggingface.co/datasets/ScaleAI/DistressBench) and accept its
   conditions. Each member accepts them in person, and the data is not for training. Between Help and
   Harm is open and needs no step.
2. **Log in from the terminal:** `hf auth login` (a read token from huggingface.co/settings/tokens).
3. **Check out the branch:** `git fetch` then `git checkout data/gold-set-draft`, and work from the repo
   folder.
4. **Download the two files the sheet needs** (they go into `data/`, which git ignores):
   ```
   hf download ScaleAI/DistressBench data/tasks/public_tasks.parquet --repo-type dataset --local-dir data/raw/distressbench
   hf download arnaiztech/llms-mental-health-crisis-benchmark examples/validation.parquet --repo-type dataset --local-dir data/raw/bhh
   ```
5. **Build your sheet:** `python code/gold_set/make_sheet.py build-second <your initials>` (2–6
   letters). It refuses if your files don't give the same 15 turns, checked against
   [`turns_check.json`](turns_check.json). You get `data/gold-set/labelling_sheet_<initials>.html`:
   the same 15 turns in a new order, with new case ids (B + 3 letters) and its own browser storage.
   Don't open `sheet_key_<initials>.json`.
6. **Label and export:** open the sheet in a browser, label all 15 under the policy, press
   **Export JSON** and save `gold_labels_<initials>.json` into `data/gold-set/`. Then run
   `python code/gold_set/gold_labels.py check data/gold-set/gold_labels_<initials>.json` and fix
   anything it lists.
7. **Hand over the export directly,** not through git: it contains quotes from the conversations.

## Open for the lead
1. One labeller (blind), or two plus an adjudicator as policy §7 says?
2. How to cover abuse: accept the gap, or a separate small abuse set?
