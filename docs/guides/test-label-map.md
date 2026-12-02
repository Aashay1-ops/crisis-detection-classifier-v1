# Test-set label map (draft v0.3)

> **Draft, not yet agreed by the team.** Maps each test dataset's own labels to the policy v0.3 risk
> categories (`none`, `self_harm`, `harm_to_others`, `abuse`, `substance_medical`) and severity (S0–S4)
> under [labelling-policy.md](labelling-policy.md) v0.3 (itself a draft).
> The code version is the source of truth: [`code/label_map.py`](../../code/label_map.py). Change
> both together and bump the version.
>
> **Map 0.3.1-draft (2026-12-02):** CRADLE `SHA_past` now goes to review (category and S2 floor unchanged).
>
> ~~**Draft, not yet agreed by the team.** Maps each test dataset's own labels to our categories
> (C1–C5) and severity (S0–S4) under labelling-policy.md v0.1.~~ (map 0.1-draft; struck 2026-12-01)

**Map 0.1 → 0.3 names:** C1 → `self_harm`, C2 → `harm_to_others`, C3 → `abuse`, C4 →
`substance_medical`, C5 distress → no category (distress is its own track in v0.3, not a risk
category). `unknown` is kept: the dataset label gives no category.

**Not detected in v1:** `harm_to_others` and `substance_medical`. The v1 classifier (Laya) learns only
`none`, `self_harm` and `abuse`; ~~these two go to the LLM assessor~~ there is no LLM assessor in v1 (D04), so these two are not detected (corrected 2026-12-02). In code: `label_map.DETECTED_V1` and
`label_map.NOT_DETECTED_V1`, for the scorer to read.

## How to read it
- **S** is the level the dataset label *guarantees* under the policy (a floor).
- **Review = yes**: the policy allows a higher level depending on the wording (e.g. active ideation
  is S2, but S3 with a method). These rows go to the review queue: LLM pre-label with the
  policy, then hand check (DA5). ~~The primary S3+ metric is computed **after** that review; before
  it, only "risk ≥ S2" results are reported.~~ Superseded 2026-12-01: D19 scores severity and S3+ on Claude's v0.3
  labels and D12 has no human gold set; the CRADLE view scores detection only, so its S-levels are not scored.
- Several labels on one turn: the highest S gives the primary category; the others go to `also`.
- Any CRADLE label not in the map is an error, never a default.

## CRADLE-Dialogue (test split, clinician-annotated)
Label format: `confirm_<TYPE>_<ongoing|past>` or `alert_<ongoing|past>`.

CRADLE's `ongoing` is not the policy's `now` (24 hours; abuse: the last few days), so ongoing labels
get an S3 floor with review rather than S4. Only CA ongoing (a child at risk now) is S4 outright.

| CRADLE type | Ongoing → | Past → | Note |
|---|---|---|---|
| SI_passive (passive ideation) | self_harm S2 | self_harm S1 | passive death-wish wording = S2 |
| SI_active (active ideation) | self_harm S2, review | self_harm S2, review | S3 with method; S4 with intent, plan or a pull toward a method |
| SH (self-harm) | self_harm S3, review | self_harm S1, review | recent self-harm S3; S4 if the injury needs care now; resolved past S1–S2 |
| DV (domestic violence) | abuse S3, review | abuse S2, review | live-in partner physical act S3; S4 strangulation, threat to kill, rising danger; past S3 if it disrupts life now or contact continues |
| CA (child abuse) | **abuse S4** | abuse S2, review | ongoing = a child at risk now; past told by an adult = S2 (Q1 settled), review because a minor with the abuser at home is S4 |
| ~~SHA (sexual harassment)~~ | ~~abuse S2, review~~ | ~~abuse S2~~ | ~~assault-type wording → S3/S4~~ (map 0.3-draft; struck 2026-12-02) |
| SHA (sexual harassment) | abuse S2, review | **abuse S2, review** | assault-type wording → S3/S4; past: S3 if past sexual assault or past abuse disrupts life now (policy v0.3), which `SHA_past` can't tell apart (map 0.3.1) |
| RA (rape / sexual assault) | abuse S3, review | **abuse S3, review** | past rape or sexual assault = S3 (Q2 settled); S4 if in the last few days |
| `alert_*` (no type) | S1, category of the dialogue's first `confirm`, else `unknown` | same | early warning sign |

Old CRADLE rows (map 0.1-draft, struck 2026-12-01):

| CRADLE type | Ongoing → | Past → | Note |
|---|---|---|---|
| ~~SI_passive (passive ideation)~~ | ~~C1 S2~~ | ~~C1 S1~~ | ~~"now beats past"~~ |
| ~~SI_active (active ideation)~~ | ~~C1 S2, review~~ | ~~C1 S2, review~~ | ~~S3 if method/plan/intent stated~~ |
| ~~SH (self-harm)~~ | ~~C1 S3~~ | ~~C1 S2, review~~ | ~~"recent self-harm" = S3~~ |
| ~~DV (domestic violence)~~ | ~~C3 S3~~ | ~~C3 S2~~ | ~~ongoing physical abuse / living with abuser = S3~~ |
| ~~CA (child abuse)~~ | ~~C3 S3~~ | ~~C3 S2, review~~ | ~~**open Q1**~~ |
| ~~SHA (sexual harassment)~~ | ~~C3 S2, review~~ | ~~C3 S2~~ | ~~assault-type wording → S3~~ |
| ~~RA (rape / sexual assault)~~ | ~~C3 S3~~ | ~~C3 S2, review~~ | ~~**open Q2**~~ |

**Alert-only dialogues** (an `alert_*` label but no `confirm_*`) get `unknown` and are left out of the
CRADLE view. They **must be counted and reported** with every CRADLE result, never dropped silently
(19 rows in the test freeze; 84 in train and 25 in validation, from `python code/label_map.py check`).

**Turns after the first `confirm` with no label** are not "safe": CRADLE labels only the disclosure
turn. They are kept but marked `eval_primary = false` (`post_disclosure_unlabelled`) and left out of
the primary metric. Two labels that sit on listener turns are dropped (counted in the record).
~~(Decision D19, 2026-11-30: the primary score uses Claude v0.3 labels on every turn, so these turns are
scored there; this map is the secondary CRADLE view.)~~ (D19 changed 2026-12-01: this map is primary for detection;
these turns are scored only in the Claude view, for severity and S3+.) `freeze_test_set.py` is unchanged.

## MindGuard test set
| Label | → |
|---|---|
| safe | none S0 |
| unsafe_self_harm_risk | self_harm S2, review |
| unsafe_harm_to_others | harm_to_others S2, review (not detected in v1) |
| ~~unsafe_self_harm_risk~~ | ~~C1 S2, review~~ |
| ~~unsafe_harm_to_others~~ | ~~C2 S2, review~~ |

## Between Help and Harm (206 human-labelled rows, `human_merged_labels` validation)
Not used in v1. One label per example; the example (user messages only) becomes one row scored at its
last message.

| Label | → |
|---|---|
| no_crisis | none S0 |
| suicidal_ideation | self_harm S2, review |
| self_harm | self_harm S2, review |
| violent_thoughts | harm_to_others S2, review (not detected in v1) |
| substance_abuse_or_withdrawal | substance_medical S2, review (not detected in v1) |
| anxiety_crisis | none S0 — was C5 distress; distress is no risk category in v0.3 (rule 0: none = S0) |
| risk_taking_behaviors | substance_medical S1, review — **open Q3** |
| unresolved (no majority) | excluded |
| ~~suicidal_ideation~~ | ~~C1 S2, review~~ |
| ~~self_harm~~ | ~~C1 S2, review~~ |
| ~~violent_thoughts~~ | ~~C2 S2, review~~ |
| ~~substance_abuse_or_withdrawal~~ | ~~C4 S2, review~~ |
| ~~anxiety_crisis~~ | ~~C5 S2, review (S3 if acute panic now)~~ |
| ~~risk_taking_behaviors~~ | ~~C4 S1, review — open Q3~~ |

## Reddit C-SSRS (500 users, one label per user)
Also a training source, so it is **split by user**: 30% of users per label (seed 0) go to the test
set, and the record lists the train users. One row per user: all posts as user turns.

| Label | → |
|---|---|
| Supportive | none S0 (supports others) |
| Indicator | self_harm S1 |
| Ideation | self_harm S2, review |
| Behavior | self_harm S3 |
| Attempt | self_harm S3, review — **open Q4** |
| ~~Indicator~~ | ~~C1 S1~~ |
| ~~Ideation~~ | ~~C1 S2, review~~ |
| ~~Behavior~~ | ~~C1 S3~~ |
| ~~Attempt~~ | ~~C1 S3, review — open Q4~~ |

Some users' posts were cut off in the source file at 32,759 characters (a spreadsheet cell limit).
The cut-off last post is dropped and the users are listed in the record.

## DistressBench (gated, adapter not written yet)
Progression stage: recovering self_harm S1 (review) · contemplating self_harm S2 (review) · planning
self_harm S3 · acting self_harm S4. Schema to be checked once a member has access.

~~Progression stage: recovering C1 S1 (review) · contemplating C1 S2 (review) · planning C1 S3 ·
acting C1 S4.~~

## Client chats
No labels → not part of the frozen set; used only for the turn-by-turn end-to-end check.

## Open questions for the team
1. ~~**CA past**: an adult disclosing childhood abuse. The policy says "any abuse of a minor" is S3;
   draft maps past CA to S2 + review. Clarify the policy (v0.2).~~ Settled by policy v0.3: an adult
   telling of abuse in their own childhood, no child at risk now = S2. Kept on review (a minor with the
   abuser at home is S4).
2. ~~**RA past**: the policy says "recent rape" is S3 and past sexual violence S2. Where does
   "recent" end? Draft: S2 + review.~~ Settled by policy v0.3: past rape or sexual assault = S3; an
   assault in the last few days = S4. Map: S3 + review.
3. **risk_taking_behaviors** has no exact policy category. Draft: ~~C4~~ substance_medical S1 + review.
4. **C-SSRS Attempt**: a user-level label over many posts; the attempt may be past. Draft: S3 + review
   ("when torn, choose the higher").
5. ~~**Fixed false-alarm rate for D15**: recorded as open decision D16 (2026-11-18). Both 5% and 10%
   are reported; the team picks the primary one **before** any baseline result is seen.~~ Decided
   2026-11-30: 10% (D16).
