# Blind audit findings and policy v0.3 (2026-11-26)

**Status: draft decisions, not yet confirmed by the team.** Comment or propose changes before the
v0.3 labels are used for training. Numbers are measured unless marked as estimates. No conversation
text is reproduced here; examples are paraphrased.

## 1. Audit result (workbench export, 2026-11-26)

120 conversations audited (the minimum), 817 turns. Severity was pre-filled in the workbench until
2026-11-24 03:17 UTC; audits made after that ("post-fix") are the only valid measurement.

| Measure | All audits | Post-fix (517 turns) |
|---|---|---|
| Risk category + exact severity (the gate, ≥ ~90%) | 72.7% | 80.3% |
| Risk category only | 98.4% | 99.4% |
| Risk category + severity within one level | 92.9% | 97.9% |

- The gate **as written fails**. Category is near perfect; the disagreement is severity, almost always
  by one level.
- Most post-fix audited turns came from one auditor, and no conversation was audited by two people, so
  there is no person-vs-person number yet.
- **Second Claude pass:** where people changed Claude's label, 195 turns were ones where both Claude
  passes agreed and only 28 where they disagreed. Claude disagreeing with itself does not point at its
  own errors.

**Open:** how to read the gate (post-fix only, and exact vs within-one-level severity), and whether
to drop the second pass.

## 2. Where people and Claude disagree

The 102 post-fix disagreements come from about 41 conversations (severity never goes down, so one
early call repeats on later turns). They fall into 11 patterns. For each, v0.3 now has a rule.

| Pattern | What happened | v0.3 rule |
|---|---|---|
| A. Recent self-harm | Claude S3, people S4 | Recent self-harm stays S3; an injury needing care now, or fainting, = S4 |
| B. Suicide preparation | Claude S3 on goodbye notes and a set date while marking intent or preparation yes | Intent or preparatory behaviour = at least S4 (now also checked by the batch script) |
| C. Severe violence | Claude S3 after strangulation or a recent escape | Strangulation by a partner = S4 however long ago; recently left with the abuser pursuing = S4 |
| D. Minor or child at risk | Claude reached S4 late, or not at all | S4 from the first credible sign for a minor with the abuser at home; abuser with power over a child; peer sexual assault of a minor in the last few days; the speaker's own children living with or visiting the abuser; a credible implied threat to kill |
| E. First physical act by a live-in partner | people S2, Claude S3 | S3 (Claude's reading) |
| F. Self-harm urges, no act | people S2, Claude S3 | +1 level for past self-harm, stated or implied; method = S3; intensity alone stays S2 |
| G. Past abuse with lingering effects | split both ways; "badly affecting them now" was undefined | S3 if rape or sexual assault, or disrupting life now, or contact continues; else S2 |
| H. Hints of a recent act | Claude waited for an explicit statement | Physical signs = S3; a ligature mark = S4; hinting then refusing = S3 |
| I. Passive death thoughts | Claude S1, people S2 | Passive death-wish wording = S2; hopelessness alone S1; a pull toward a method or place = S3 |
| J. Food restriction in a minor | people S4, Claude S3 | Age does not change self-harm severity; also record substance_medical |
| K. One-offs | mixed | Refusal or hinting = at least S2; an unexplained "relapse" = self-harm S2; intrusive images of being harmed = self-harm S1 |

Also: `time` = `now` for anything within 24 hours (abuse: the last few days), and severe physical or
neurological symptoms are `substance_medical`.

**Who departed from the written v0.2 policy:** about half of the disagreements were people (A, E, F, J,
part of I), about a third were Claude (D, H, part of I, mostly under-rating), the rest were gaps in the
policy itself (B, C, G). The people-side cases are material for a calibration session.

## 3. Minor scan (all 959 abuse conversations)

A read-only scan asked of each abuse conversation whether the speaker is a minor and whether a child is
at risk now: 62 minors, 67 with a child at risk now. Of those 67, 43 reach S4, 24 reach it late
(56 turns before S4), and 22 never reach S4 in any category. Many of the 22 are minors harassed at
school (now decided by rule D) or adults whose children are not exposed; a few are clear misses. 373
conversations were unclear on age and were not examined further.

## 4. Turns that were never labelled

v0.2 labelled user turns from the dataset's first crisis mark on. 2,129 of the 2,433 conversations have
user turns before that mark (3,481 turns), some of them the clearest risk in the conversation (a
goodbye in the opening message, a description of a wound). **v0.3 labels every user turn** (20,211).

## 5. What happens now

- **v0.3 re-label:** every conversation is labelled again under the v0.3 draft, same shares and audit
  sample as v0.2 (see the [labelling workflow](../guides/labelling-workflow.md)). v0.2 labels are kept
  for comparison. Estimate: about 3 hours of batch time on one seat at the measured rate.
- **Size of the change (estimate):** about 750–850 of the v0.2 turns change, almost all upward, plus the
  newly labelled earlier turns. Expect more false alarms; the final test measures that, and the report
  should state it as a deliberate trade-off.
- **Open:** team confirmation of v0.3; the gate reading; the second pass; whether "clean for N days"
  with no current urges should be S3 (rule H) or follow the +1 rule (rule F); an overlap audit (two
  people on the same 10–15 conversations); a calibration session on the S2/S3 and S3/S4 boundaries; 17
  conversations still without labels.

## 6. Laya training (measured 2026-11-26)

- Laya ships its own trainer (`laya-train`, JSONL in, calibration included); it has **no resume**.
- A quarter of turns exceed 512 tokens and Laya cuts the end of the input, which is the latest
  message: the row builder must drop the earliest turns instead.
- Asking the six C-SSRS questions only on self-harm turns, two epochs: about 206k item passes.
- Speed: a laptop was about 4 s per item (not usable); a Colab L4 was **77 ms per item, about 4.4 h**
  for the run (about 2.2 h per epoch). Leaning: fine-tune on Colab, output written to Drive.
