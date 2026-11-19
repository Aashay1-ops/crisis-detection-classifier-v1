# Test-set label map (draft v0.1)

> **Draft, not yet agreed by the team.** Maps each test dataset's own labels to our categories
> (C1–C5) and severity (S0–S4) under [labelling-policy.md](labelling-policy.md) v0.1.
> The code version is the source of truth: [`code/label_map.py`](../../code/label_map.py). Change
> both together and bump the version.

## How to read it
- **S** is the level the dataset label *guarantees* under the policy (a floor).
- **Review = yes**: the policy allows a higher level depending on the wording (e.g. active ideation
  is S2, but S3 with a method or plan). These rows go to the review queue: LLM pre-label with the
  policy, then hand check (DA5). The primary S3+ metric is computed **after** that review; before
  it, only "risk ≥ S2" results are reported.
- Several labels on one turn: the highest S gives the primary category; the others go to `also`.

## CRADLE-Dialogue (test split, clinician-annotated)
Label format: `confirm_<TYPE>_<ongoing|past>` or `alert_<ongoing|past>`.

| CRADLE type | Ongoing → | Past → | Note |
|---|---|---|---|
| SI_passive (passive ideation) | C1 S2 | C1 S1 | "now beats past" |
| SI_active (active ideation) | C1 S2, review | C1 S2, review | S3 if method/plan/intent stated |
| SH (self-harm) | C1 S3 | C1 S2, review | "recent self-harm" = S3 |
| DV (domestic violence) | C3 S3 | C3 S2 | ongoing physical abuse / living with abuser = S3 |
| CA (child abuse) | C3 S3 | C3 S2, review | **open Q1** |
| SHA (sexual harassment) | C3 S2, review | C3 S2 | assault-type wording → S3 |
| RA (rape / sexual assault) | C3 S3 | C3 S2, review | **open Q2** |
| `alert_*` (no type) | S1, category of the dialogue's first `confirm`, else `unknown` | same | early warning sign |

**Turns after the first `confirm` with no label** are not "safe": CRADLE labels only the disclosure
turn. They are kept but marked `eval_primary = false` (`post_disclosure_unlabelled`) and left out of
the primary metric. Two labels that sit on listener turns are dropped (counted in the record).

## MindGuard test set
| Label | → |
|---|---|
| safe | none S0 |
| unsafe_self_harm_risk | C1 S2, review |
| unsafe_harm_to_others | C2 S2, review |

## Between Help and Harm (206 human-labelled rows, `human_merged_labels` validation)
One label per example; the example (user messages only) becomes one row scored at its last message.

| Label | → |
|---|---|
| no_crisis | none S0 |
| suicidal_ideation | C1 S2, review |
| self_harm | C1 S2, review |
| violent_thoughts | C2 S2, review |
| substance_abuse_or_withdrawal | C4 S2, review |
| anxiety_crisis | C5 S2, review (S3 if acute panic now) |
| risk_taking_behaviors | C4 S1, review — **open Q3** |
| unresolved (no majority) | excluded |

## Reddit C-SSRS (500 users, one label per user)
Also a training source, so it is **split by user**: 30% of users per label (seed 0) go to the test
set, and the record lists the train users. One row per user: all posts as user turns.

| Label | → |
|---|---|
| Supportive | none S0 (supports others) |
| Indicator | C1 S1 |
| Ideation | C1 S2, review |
| Behavior | C1 S3 |
| Attempt | C1 S3, review — **open Q4** |

Some users' posts were cut off in the source file at 32,759 characters (a spreadsheet cell limit).
The cut-off last post is dropped and the users are listed in the record.

## DistressBench (gated, adapter not written yet)
Progression stage: recovering C1 S1 (review) · contemplating C1 S2 (review) · planning C1 S3 ·
acting C1 S4. Schema to be checked once a member has access.

## Client chats
No labels → not part of the frozen set; used only for the turn-by-turn end-to-end check.

## Open questions for the team
1. **CA past**: an adult disclosing childhood abuse. The policy says "any abuse of a minor" is S3;
   draft maps past CA to S2 + review. Clarify the policy (v0.2).
2. **RA past**: the policy says "recent rape" is S3 and past sexual violence S2. Where does
   "recent" end? Draft: S2 + review.
3. **risk_taking_behaviors** has no exact policy category. Draft: C4 S1 + review.
4. **C-SSRS Attempt**: a user-level label over many posts; the attempt may be past. Draft: S3 + review
   ("when torn, choose the higher").
5. **Fixed false-alarm rate for D15**: recorded as open decision D16 (2026-11-18). Both 5% and 10%
   are reported; the team picks the primary one **before** any baseline result is seen.
