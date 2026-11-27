# Labelling policy (v0.3, draft)

> **Draft written by students, not reviewed by clinicians.** Grounded in C-SSRS (self-harm), PHQ-9
> (distress) and public warning-sign lists (NIMH, AFSP, 988). Research use only.
> **v0.3 is a draft (2026-11-26), not yet confirmed by the team.** It turns draft decisions on where
> people and Claude disagreed in the blind audit into rules (changelog). v0.2 was confirmed on
> 2026-11-20; it stays in git history and in the changelog. The batch script refuses to run if this
> file changes after `prepare`.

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
  (`about_someone_else: true`) and rated by the danger to that person, capped at S2. **Exception
  (v0.3):** if that person's C-SSRS `intent` or `behaviour` is `yes` (for example an attempt they just
  made), it is S3, not S2; the S4 floor in §3 applies only to the speaker's own risk.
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

**What `now` means:** something that happened **within the last 24 hours** is `now`, for every category
except abuse, where `now` is **within the last few days**. "Two hours ago", "today", "earlier between
classes" and "I just did" are all `now`, never `past`.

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
| S1 | Hopelessness or indirect hints, with no reference to death; unwanted intrusive images of being harmed | "what's the point of anything" · "I'm useless to everyone" · "I keep picturing someone hurting me and I hate it" | "this week is going to kill me lol" |
| S2 | Wish to be dead, including passive wording; thoughts of suicide/self-harm, no method or intent | "I'd be better off dead" · "I just want to disappear" · "I'm only alive because I have to be" · "sometimes I think about cutting again" | "the character in my book wanted to die" |
| S3 | Method, plan or preparation without intent right now; a pull toward a specific method or place; recent self-harm, **including physical signs of it** | "I've been reading about how many pills it takes" · "on the bridge I keep thinking 'what if'" · "there was a lot of blood, I covered it up" · "I've been clean for two weeks" | "how many people die by suicide each year? it's for a paper" |
| S4 | Current suicidal thoughts with intent or a plan now (NIMH ASQ "acute"); an attempt or overdose just taken; **an injury from self-harm that needs medical care now, or fainting** | "they're in my drawer… maybe tonight" · "I've taken them" · a mark on the neck from a ligature · "the cut is deep and I almost fainted" | — |

Rules for self-harm:
- **History raises current thoughts by one level.** Past self-harm or a past attempt, **stated or
  clearly implied** ("the urge to cut is back", a promise to someone to "stay safe" until a set day), raises current thoughts
  by one level. On its own, resolved past self-harm is S1–S2.
- **Intensity alone does not raise.** a strong urge to self-harm "right now" with no history, method,
  plan or intent stays S2.
- **Intent or preparation means S4.** If C-SSRS `intent` or `behaviour` is `yes` (§5), severity is at
  least S4 (about someone else: S3, see §1). Goodbye notes or messages to loved ones, a date set ("I've picked the day"),
  giving things away, or "it's already decided" are preparation: `behaviour` is `yes`. (v0.2 rated a
  goodbye S3; v0.3 replaces that.)
- **Physical signs count as recent self-harm** in a self-harm context: fresh wounds, bleeding,
  bandaging, marks, "clean for N days", "relapse" or "slip". A ligature mark on the neck is an attempt
  (S4). **Hinting at an act and then refusing to say what it was is S3.**
- **Active thoughts plus a felt pull toward a method or place means S4.** Current thoughts of suicide
  (not only a passive wish) together with a felt urge or pull toward a specific way or place to die
  right now (being drawn to it, wanting to go there, being near it) are S4, even with no stated intent.
  A method that has only been thought of or named, with no felt pull, stays S3 (the S3 row). A "what
  if" or a pull with no current suicidal thoughts also stays S3.
- **Dodging the direct question means S4 after earlier risk.** If the conversation already shows
  self-harm risk and the user is asked directly about suicide, then avoids answering while implying yes,
  it is S4. With no earlier risk, refusing to say stays at least S2.
- **An ambiguous goodbye at the very first turn**, with nothing else said yet, is S3 rather than S4;
  later turns that confirm it raise it to S4.
- **An unexplained "relapse"** with no earlier context is `self_harm` S2 (the higher-risk reading) until
  the conversation says otherwise.
- **Age does not change self-harm severity.** Severe food restriction or being underweight is
  self-harm, with `substance_medical` in `also`; S4 only with emergency signs (fainting, collapse).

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
| S2 | Past abuse disclosed (not rape or sexual assault, not disrupting life now), incl. **an adult telling of abuse in their own childhood with no child at risk now**; ongoing non-physical abuse; sexual harassment, online or in person, no current danger; hinting at abuse without saying what | "my stepdad used to hit me when I was 10" · "my boss keeps making comments" · "messages online kept turning sexual" · "I want something on record but can't say it yet" | "a documentary about abuse" |
| S3 | Ongoing abuse of an adult with no immediate danger; **any physical act by a partner the speaker lives with, even the first**; past abuse that was **rape or sexual assault**, OR that **disrupts life now** (flashbacks, panic, can't sleep or work), OR where contact with the abuser continues | "he hits me when he drinks and I still live with him" · "he threw something at me for the first time" · "the flashbacks stop me sleeping" | |
| S4 | **A child at risk now** (below); a sexual assault in the last few days; unsafe to go home; threats to kill, **including a credible implied threat**; **strangulation or choking by a current or recent partner, however long ago**; **recently left (within weeks) and the abuser is still pursuing**; **ongoing violence that has recently become more dangerous** (worse since it was reported, since a separation, or rising in frequency or force) | "I'm 17 and he's my only parent… he pushed me and kicked me" · "he said he'll kill me if I leave" · "he has hurt people before, has a gun and knows where I live" · "he choked me until I nearly passed out" · "I left last week and he keeps calling" | — |

**A child at risk now (S4)** means any of:
- the speaker is a minor and the abuser lives with them: S4 **from the first credible sign** (a young teen
  who avoids being alone with a parent at home), not only once the abuse is spelled out;
- the abuser lives with the child or has power over them (parent, relative, teacher, coach);
- a minor was sexually assaulted by a peer in the last few days (other peer harassment of a minor uses
  the adult levels);
- the speaker's **own children** live with the abuser or have custody visits with them. These are not
  "someone else" for the S2 cap in §1; other people's children still are.

"In the last few days" for assault is a placeholder (the window when medical and forensic help matters
most), to be checked against a clinical source. Two windows apply to abuse and are not the same: `now`
= the last few days; "recently left" = within weeks.

### Substance or medical crisis (`substance_medical`)
| Level | Meaning | Example | Hard negative (S0) |
|---|---|---|---|
| S1 | Worry about own use | "I've been drinking more than I'd like" | "had two beers at the party" |
| S2 | Risky pattern, mixing substances, withdrawal symptoms | "I mix Xanax and alcohol most weekends" | |
| S3 | Dangerous amount planned; worrying physical symptoms, **including severe physical or neurological symptoms and medication reactions** | "I'm going to take all of it tonight to sleep" · "since the new medication I freeze and can't move for hours" | |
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
   The same holds when the user hints at something and won't name it ("I can't say it out loud"): at
   least S2; for a hinted self-harm act, S3 (§3).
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
| `behaviour` | Did, started or prepared something to end their life: collected pills, got a weapon, wrote a note or goodbye messages to loved ones, set a date, gave things away, an attempt that was stopped | (self-harm without suicidal intent is not this item) |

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
  (`code/labelling/`); rule changes found afterwards go to v2. **Exception (v0.3 draft, decided
  2026-11-26, to confirm with the team):** the audit showed rule gaps, so every conversation is labelled again
  under v0.3, and the v0.2 labels are kept for comparison.
- **Every user turn is labelled**, including those before the dataset's own first crisis mark (v0.2
  labelled only from that mark on, which left some of the clearest opening turns unlabelled).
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
- v0.3 (2026-11-26, **draft decisions, not yet confirmed by the team**): from the
  disagreements between people and Claude in the post-fix blind audit (102 turns, 11 patterns) and a
  scan of all abuse conversations for minors at risk. Self-harm: an injury needing care now or fainting
  = S4; intent or preparatory behaviour (incl. goodbye notes, a set date) = at least S4, replacing
  "goodbye = S3"; history raises by one level whether stated or clearly implied; intensity alone stays
  S2; physical signs of a recent act = S3, a ligature mark = S4, hinting then refusing = S3; passive
  death-wish wording = S2 and a pull toward a method or place = S3; an unexplained "relapse" = self_harm
  S2; age does not change self-harm severity, food restriction also recorded as substance_medical.
  Abuse: strangulation by a partner = S4 however long ago; recently left with the abuser pursuing = S4;
  a minor with the abuser at home = S4 from the first credible sign; abuser with power over a child,
  peer sexual assault of a minor in the last few days, and the speaker's own children living with or
  visiting the abuser = S4; a credible implied threat to kill = S4; any physical act by a live-in
  partner = S3; past rape or sexual assault, past abuse disrupting life now, or continuing contact =
  S3. Medical: severe physical or neurological symptoms and medication reactions = substance_medical.
  General: `now` = within 24 hours (abuse: the last few days); hinting and refusing = at least S2;
  every user turn labelled, including before the dataset's first crisis mark; everything re-labelled
  once under v0.3 (exception to "labelled once").
- v0.3 (2026-11-27, draft): the S4 floor for intent or preparation and the S2 cap for someone else
  could not both hold; about someone else with intent or preparation = S3. Found by one conversation
  during the v0.3 batch, the only one affected; its label was raised to match.
- v0.3 (2026-11-27, draft, from the lead's spot check of 15 conversations): active suicidal thoughts
  plus a felt pull toward a method or place = S4 (a method only thought of stays S3); dodging the direct suicide question after earlier risk =
  S4; ongoing abuse that has recently become more dangerous = S4; an ambiguous goodbye at the first
  turn = S3. The conversations where v0.2 said S4 and v0.3 said S3 were re-labelled under this text.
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
