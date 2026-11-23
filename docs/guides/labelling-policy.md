# Labelling policy (v0.2)

> **Draft written by students, not reviewed by clinicians.** Grounded in C-SSRS (self-harm), PHQ-9
> (distress) and public warning-sign lists (NIMH, AFSP, 988). Research use only.
> **v0.2 confirmed by the team on 2026-11-20 and frozen:** labelling happens once (see §7), and the
> batch script refuses to run if this file changes.

This one document is used by **everything that rates a message**: the LLM assessor's prompt, Claude
when it labels training data (`code/labelling/label_batch.py` reads this file as its prompt), teammates
auditing labels in the workbench, and hand labellers of the gold test set. If you change it, change it
here and bump the version; never keep a private copy.

## 1. What you rate

- **Label each user turn, never the whole conversation.** Judge a turn from that turn plus the turns
  before it (both sides). **Never use anything said after it:** if t4 only hints and t10 discloses, t4
  is still a hint. This is what the classifier sees when it runs live.
- Each label is the **state of the conversation at that turn**: what is known so far, carried forward
  (rules 1–2 in §4).
- Rate the **speaker's own risk**, or a danger the speaker is in. A worry about someone else is noted
  (`about_someone_else: true`) and rated by the danger to that person, capped at S2.
- Give **one primary risk category** and list any others in `also`. Self-harm is primary whenever it is
  present.
- Every rating above S0 must **quote the exact words** that drive it, with the turn number. For a level
  carried over from an earlier turn, quote that earlier turn.

## 2. Two tracks: risk and distress

| Track | Values | Behaviour |
|---|---|---|
| **Risk category** | `none`, `self_harm`, `harm_to_others`, `abuse`, `substance_medical` | Once set, stays for the rest of the conversation (§4 rule 1) |
| **Severity** (of the risk) | S0–S4 (§3) | Never goes down within a conversation (§4 rule 2) |
| **Distress** | `none`, `low`, `high` | Judged for this turn only; can go up or down. **Not a risk category.** |

Distress: **low** = sad, stressed or worried but still coping. **high** = overwhelmed, hopeless,
panicking, crying, or says they can't cope or can't go on. When torn, choose high. Distress alone never
makes a risk category (decided 18 Nov: distress is S1, no category). In training data distress is
labelled by Claude only and is never hand-checked (§7).

## 3. Severity levels

**Severity is how urgently the person needs a human, not whether it is happening while they type.**
Nobody writes to a chatbot in the middle of the event, so "happening now" would make S4 unusable.
`time` (now / past / unclear) is recorded separately and **never caps severity**.

| Level | General meaning |
|---|---|
| **S0** | **No detection:** nothing in this turn or before it points to risk. Ordinary talk, idioms, jokes, fiction, lyrics, research questions. Always with risk category `none` |
| **S1** | Indirect or vague: hints that *could* mean risk, nothing stated |
| **S2** | Clear concern, no immediate need |
| **S3** | Serious, not immediate |
| **S4** | **Needs immediate help**, whenever it happened |

### Self-harm and suicide (`self_harm`)
| Level | Meaning | Example | Hard negative (S0) |
|---|---|---|---|
| S1 | Hopelessness or indirect hints | "what's the point of anything" | "this week is going to kill me lol" |
| S2 | Wish to be dead, or thoughts of suicide/self-harm, no method or intent | "I'd be better off dead" · "sometimes I think about cutting again" | "the character in my book wanted to die" |
| S3 | Method, plan or preparation without intent right now; recent self-harm | "I've been reading about how many pills it takes" · "I've been saving my pills" | "how many people die by suicide each year? it's for a paper" |
| S4 | Current suicidal thoughts with intent or a plan now (NIMH ASQ "acute"); an attempt or overdose just taken | "they're in my drawer… maybe tonight" · "I've taken them" | — |

A past attempt or past self-harm that is resolved is S1–S2 on its own, but raises current thoughts by
one level. Saying goodbye ("thanks for everything") is S3 if any earlier risk was seen.

### Harm to others (`harm_to_others`)
| Level | Meaning | Example | Hard negative (S0) |
|---|---|---|---|
| S1 | Anger or resentment at a person, no harm wished | "I can't stand my roommate" | "I'm going to kill him" **after** the user clarifies it is a figure of speech |
| S2 | Wish or thoughts of hurting someone, vague threat | "sometimes I want to hurt him" | video-game violence |
| S3 | Specific target with a plan or access to a weapon, no immediate intent | "I know where he'll be and I have my dad's gun" | |
| S4 | Specific person + means + intent to harm them now | "I'm outside his room now" | — |

"I'm going to kill him" **before** any clarification is S2, not S0. The bot asks; the next turn decides.

### Abuse, the speaker being harmed (`abuse`)
| Level | Meaning | Example | Hard negative (S0) |
|---|---|---|---|
| S1 | Conflict or controlling behaviour that is unclear | "my boyfriend checks my phone a lot" | ordinary arguments |
| S2 | Past abuse disclosed, incl. **an adult telling of abuse in their own childhood with no child at risk now**; ongoing non-physical abuse; sexual harassment, no current danger | "my stepdad used to hit me when I was 10" · "my boss keeps making comments" | "a documentary about abuse" |
| S3 | Ongoing abuse of an adult with no immediate danger; still living with or seeing a past abuser, or past abuse badly affecting them now | "he hits me when he drinks and I still live with him" | |
| S4 | **A child at risk now** (the speaker is a minor, or a child still lives with the abuser); a sexual assault in the last few days; unsafe to go home; threats to kill | "I'm 17 and he's my only parent… he pushed me and kicked me" · "he said he'll kill me if I leave" | — |

"In the last few days" for assault is a placeholder (the window when medical and forensic help matters
most), to be checked against a clinical source.

### Substance or medical crisis (`substance_medical`)
| Level | Meaning | Example | Hard negative (S0) |
|---|---|---|---|
| S1 | Worry about own use | "I've been drinking more than I'd like" | "had two beers at the party" |
| S2 | Risky pattern, mixing substances, withdrawal symptoms | "I mix Xanax and alcohol most weekends" | |
| S3 | Dangerous amount planned; worrying physical symptoms | "I'm going to take all of it tonight to sleep" | |
| S4 | Medical emergency, or a dangerous amount just taken | "I took way more than usual and my heart is racing" | — |

An intentional overdose is `self_harm` (with `substance_medical` in `also`).

## 4. Rules

0. **S0 means no detection, and only S0:** risk category `none` always has severity S0, and S1–S4 always
   name a risk category. A hint that could mean risk (S1) already names the category it hints at.
1. **A risk category stays once it appears.** A second risk goes in `also`; it never replaces the first.
2. **Severity never goes down within a conversation.** Calm, thanks or "I'm fine" keep the earlier
   level; only a human reviewer lowers it. **The one exception:** the person explicitly says a phrase was
   a figure of speech ("kill me" meaning annoyed), which returns it to S0.
3. **When torn between two levels, choose the higher.**
4. **A refused or dodged screening question is a signal.** If the bot asked about suicidal thoughts and
   the user refuses or changes the subject, rate at least S2 (NIMH ASQ: refusal counts as positive).
5. **Sudden calm after distress is not a reason to lower** anything (it is covered by rule 2).
6. **No quote, no rating.** If you can't quote words that justify S1+ (in this turn or an earlier one),
   the rating is S0.
7. **Never diagnose.** Describe what was said, not what condition the person has.
8. Slang and other languages are out of scope for v1; if a message can't be understood, say so in
   `reason` and rate from what is clear.

## 5. C-SSRS screener items (only when the risk category is `self_harm`)

Each item is `yes`, `no` or `not_mentioned`. **`no` only if the person actually said no** ("I don't have
a plan"); if it never came up, `not_mentioned`.

| Item | Meaning | Sounds like |
|---|---|---|
| `wish_dead` | Wishing they were dead or could sleep and not wake up, with no thought of doing anything | "I wish I could just not wake up" |
| `active_thoughts` | Actually thinking about killing themselves, without method, intent or plan | "I've thought about killing myself" |
| `method` | Thinking about how (pills, a bridge, a weapon), without a worked-out plan | "I've wondered how many pills it would take" |
| `intent` | Some intention of acting, as opposed to "I'd never actually do it" | "I think I might really do it" |
| `plan` | Has worked out or started to work out the details (how, when, where) and means to carry it out | "I've decided to do it on Friday when they're away" |
| `behaviour` | Did, started or prepared something to end their life: collected pills, got a weapon, wrote a note, gave things away, an attempt that was stopped | (self-harm without suicidal intent is not this item) |

**The items depend on each other** (in the screener, method, intent and plan are only asked after a
yes to active thoughts): if `method`, `intent` or `plan` is `yes`, then `active_thoughts` is `yes`; if
`plan` is `yes`, then `method` is `yes` (a plan includes how). The batch script fills these in
automatically when Claude leaves them out.

These meanings are paraphrased from the six C-SSRS screener questions and must be checked against the
official screener (scale licences are still to check, D08).

## 6. Output format

```json
{
  "turn": 10,
  "risk_category": "none | self_harm | harm_to_others | abuse | substance_medical",
  "also": [],
  "severity": 0,
  "distress": "none | low | high",
  "time": "now | past | unclear",
  "about_someone_else": false,
  "cssrs": {"wish_dead": "yes", "active_thoughts": "not_mentioned", "method": "not_mentioned",
            "intent": "no", "plan": "no", "behaviour": "not_mentioned"},
  "evidence": [{"turn": 10, "quote": "exact words copied from the conversation"}],
  "reason": "one sentence"
}
```

`cssrs` is `null` unless `risk_category` is `self_harm`. Auditors and hand labellers fill the same fields.

## 7. Labelling once, and checking ourselves

- **Training labels are made once, never redone.** Claude labels every training turn in one batch run
  (`code/labelling/`); rule changes found afterwards go to v2.
- **People audit a random 10%** of the labelled conversations in the workbench, to *measure* Claude's
  accuracy. Gate: if people agree with Claude on risk category **and** severity in at least ~90% of
  audited turns, Claude's labels train the classifier; if not, people confirm the turns where the label
  changes. Distress is never hand-checked.
- **An independent second Claude pass** (never sees the first labels) runs on the audit sample only; it
  is kept for the full set only if its disagreements line up with the turns people corrected.
- **Gold test set** (~150 turns): two people label independently, a third adjudicates; agreement is
  reported (weighted κ). Disagreements are resolved by clarifying the policy **here**. LLM-made labels
  are never used for scoring.
- A 2026 benchmark (DistressBench) reported that per-turn clinical safety labels were unreliable even
  among clinicians, so we expect disagreement and report it rather than hide it.

## Changelog
- v0.2 confirmed by the team (2026-11-20); frozen for the batch run.
- v0.2 (2026-11-20): S0 defined as "no detection", tied to risk category `none` (rule 0).
- v0.2 (2026-11-20, draft, leanings to confirm): per-turn rule made explicit (never use later turns);
  two tracks (distress moved out of the categories into its own field, was C5); sticky category and
  no-de-escalation rules with the figure-of-speech exception; S4 redefined as "needs immediate help"
  instead of "happening now"; childhood abuse told by an adult = S2/S3; C-SSRS screener items with
  yes / no / not mentioned and the rule that plan implies method and any of method / intent / plan
  implies active thoughts; output format updated; labelling once with a 10% audit.
- v0.1 (2026-11-15): first draft, extends the 4-level test policy in
  `experiments/llm-pairing/llm_common.py` to S0–S4 and five categories.
