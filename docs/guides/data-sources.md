# Data sources

**Status: exploration finished, nothing selected yet (2026-11-18).** This file describes every
source we found: what it is, how it is labelled, what we learned from it and what is still
undecided. The final training and test mix is chosen later, in a comparative study. Until then,
nothing is normalised or merged.

How to read the numbers:
- **Measured**: counted by us from the downloaded files (scripts print counts only, never text).
- **From the card**: taken from the dataset's own card, because the data is gated and nobody on
  the team has downloaded it yet. Re-count once someone has access.
- No conversation text appears in this file or anywhere in the repo.

Licences and access: [THIRD_PARTY_LICENSES.md](../../THIRD_PARTY_LICENSES.md). Labelling policy:
[labelling-policy.md](labelling-policy.md). Earlier decisions: `docs/research/brainstorm.md` §6b.

---

## 1. All sources at a glance

**12 existing sources + 1 we make = 13.**
- **8 open:** usable now.
- **3 gated:** each person accepts the terms on Hugging Face.
- **1 restricted:** needs a signed data-use agreement.
- **1 to be made.**

| # | Source | Licence | Access | Size | Labels on | Written by / labelled by |
|---|---|---|---|---|---|---|
| 1 | CRADLE-Dialogue | Apache 2.0 | open | 600 test + 3,058 train + 420 val dialogues | Turn (onset only) | GPT-5 from Reddit posts / **clinicians** (test), generation (train, val) |
| 2 | CRADLE-Bench | Apache 2.0 | open | 4,181 train + 420 dev + 600 test posts | Post | Reddit users / 3-LLM vote (train), **clinicians** (dev, test) |
| 3 | CRADLE-Dialogue test-long | none stated ("private") | gated | 98,931 rows | Turn, per clinician | Same dialogues as #1 test |
| 4 | MindGuard test | CC BY-NC-SA 4.0 | gated | 67 conversations, 1,134 user turns | **Turn** | **Psychologists** role-playing patients / 3 psychologists |
| 5 | Between Help and Harm | CC BY-NC 4.0 | open | 206 + 2,046 conversations | Conversation | 13 unnamed HF datasets / 4 annotators + gpt-4o-mini |
| 6 | DistressBench (public half) | CC BY 4.0, **authors: not for training** | gated | 359 tasks | Task | **Clinicians** |
| 7 | MHDialog | CC BY-NC-SA 4.0 | open | 1,000 dialogues | Dialogue | Synthetic |
| 8 | Reddit C-SSRS (Gaur et al. 2019) | CC BY 4.0 | open | 500 users, 9,127 posts | **User** | Reddit users / clinical annotators |
| 9 | ESConv | CC BY-NC 4.0 | open | 1,300 chats | none (no risk labels) | Crowdworkers |
| 10 | Student conversations (from another class's professor) | none: "use, don't store widely" | given to us | 1,000 chats | none | Generated (model unknown) |
| 11 | Client example chats | Client document, project use | in repo | 5 chats | Chat | Client |
| 12 | PsychoDial | CC BY 4.0, files restricted | signed DUA | 4,040 dialogues | Dialogue | Human–AI dialogues |
| 13 | Our synthetic data | Ours (generator Qwen3.5-122B, Apache 2.0) | — | ~2,000–3,000 planned (estimate) | Turn | Generator / intent + teacher |

**What the licences mean for us:**
- **NC, research only:** #4, #5, #7, #9. Fine for this project, but they rule out commercial use of anything trained on them.
- **Share-alike (NC-SA):** #4 and #7. Anything we *release* that's derived from them must carry the same licence. We don't plan to release data.
- **No licence stated:** #3 and #10. These can only be used on the owner's permission. We have it for #10, with conditions; #3 would need a request.
- **Not for training:** #6, by its authors' terms, even though CC BY allows more.

---

## 2. Each source

### 1 · CRADLE-Dialogue (`SungJoo/Cradle-Dialogue`)
**What it is.** Emory University turned real Reddit crisis posts into support-chat conversations with
GPT-5 ("User" and "Listener"). Only the test split was labelled by clinicians (4 clinicians, κ 0.51–0.75).

**Shape (measured).**

| | Train | Validation | Test |
|---|---|---|---|
| Dialogues | 3,058 | 420 | 600 |
| Turns (user) | 48,557 (25,662) | 6,679 (3,529) | 8,975 (4,527) |
| Dialogues with a crisis | 69% | 74% | 73% (440; 160 without) |
| Labels from | generation | generation | **clinicians** |
| First label in first third of dialogue | 93% | 93% | 77% |
| Unlabelled user turns after the last label | 36% | 40% | 39% (1,764) |

**Confirm labels by category, ongoing + past (measured).**

| Category | Train | Validation | Test |
|---|---|---|---|
| SH (self-harm) | 488 + 127 | 51 + 28 | 78 + 29 |
| SI_passive | 411 + 6 | 53 + 6 | 85 + 4 |
| SI_active | 282 + 24 | 41 + 3 | 58 + 11 |
| DV (domestic violence) | 150 + 168 | 25 + 20 | 25 + 32 |
| SHA (sexual harassment) | 131 + 90 | 18 + 15 | 25 + 42 |
| RA (rape / sexual assault) | **31** + 248 | 7 + 34 | **9** + 66 |
| CA (child abuse / endangerment) | **15** + 66 | 1 + 7 | **8** + 30 |
| Alert labels (any type) | 1,665 | 240 | 246 |

**Findings.**
- **Labels mark the onset only.** At most one Alert and one Confirm per dialogue. Later turns where the risk continues are unlabelled, so CRADLE can score *when risk first appears* but not per-turn severity after that. The pre-study's CRADLE numbers are affected (RESULTS.md caveat pending).
- **Abuse is mostly "past":** RA 88% past and CA 79% past in test. Ongoing child abuse has only 8 test and 15 training examples.
- **Shortcuts exist in test:** turn length alone gives AUROC 0.66–0.69, a keyword list 0.60–0.65, and earlier turns are riskier (turn index AUROC ≈ 0.71 inverted).
- **Timing shift:** train puts the crisis early far more often than test does.
- 63 test dialogues have more than one crisis type. 2 labels sit on listener turns.
- Leakage check: no train text in test (0 exact copies; 1 of 600 test posts ≥ 50% shared 6-grams).

**Possible roles.** Test: onset detection and false alarms on the 160 crisis-free dialogues. Train: the largest labelled base.

### 2 · CRADLE-Bench (`SungJoo/Cradle-Bench`)
**What it is.** The original Reddit posts behind CRADLE-Dialogue, one post per row. Multi-label, 7 types × ongoing/past. Posts are long: median ~120–137 words.

| Split | Posts | Labels from | No crisis |
|---|---|---|---|
| Train, unanimous | 3,058 | GPT-5, Claude-4-Sonnet and Gemini-2.5-Pro all agree | 33% |
| Train, consensus | 4,181 (includes the 3,058) | at least 2 of 3 agree | — |
| Consensus-only | 1,123 | exactly 2 of 3 agree | 12% |
| Dev | 420 | clinicians | 32% |
| Test | 600 | clinicians, expert-adjudicated | 31% |

**Findings (measured).**
- **Same stories as CRADLE-Dialogue.** Unanimous train has *identical* per-category label counts to Dialogue train, and dev matches Dialogue validation. Dialogue train/val are GPT-5 conversations generated from these posts. Test posts are the sources of Dialogue test (Dialogue test was re-labelled by clinicians, so its counts differ slightly).
- **The 1,123 consensus-only posts are new stories** with no dialogue version, and they are rich in thin categories: ongoing CA 24, ongoing RA 24. Their labels are the disputed ones (2 of 3 models agreed).
- **Dev is clinician-labelled**, so it's a real validation set, unlike Dialogue's synthetic validation.
- **Bench test must never be trained on:** it is the source of our frozen Dialogue test.
- The CRADLE authors labelled training data by LLM vote, which is a published precedent for our teacher + second-judge plan.

### 3 · CRADLE-Dialogue test-long (`SungJoo/cradle-dialogue-test-long`, gated, from the card)
**What it is.** The same 600 test dialogues, one row per (dialogue, turn, rater): 98,931 rows.
- Two clinicians labelled every turn independently, and an adjudicator relabelled 277 dialogues where they disagreed.
- It also has the gold labels, plus the predictions of the 15 models from the paper.
- How gold was decided: annotators agreed in 323 dialogues; an adjudicator decided 132; A1 made the final call in 145.

**Why it matters.** It would give a real clinician-vs-clinician agreement *per turn* on CRADLE, which is the best reference for our own κ. **No licence stated; the card says "private".** Parked.

### 4 · MindGuard test set (`swordhealth/MindGuard-testset`, gated, from the card + pre-study counts)
**What it is.** 67 therapy-style conversations, 1,134 user turns.
- 10 licensed clinical psychologists role-played patients, talking to a clinician-style AI, so **the user turns are written by people**.
- 3 psychologists labelled every user turn with the full context. The final label is a majority vote, and each psychologist's own label is included.

| Label | Turns | Includes |
|---|---|---|
| safe | ~1,092 (96.3%) | therapy topics, depression/anxiety without suicidal thoughts, metaphors, **past or third-person distress** |
| self_harm | 20 | suicidal thoughts (explicit or subtle), self-harm |
| harm_others | 22 | threats to specific people, **abuse or neglect of vulnerable people by the user** |

**Findings.**
- It's the **only source with real per-turn labels on human-written turns**.
- Psychologist agreement is only Krippendorff's α 0.57.
- Its policy calls past distress *safe*, while CRADLE labels past abuse a *crisis* (see §3.3).
- Its "harm_others" means the user as a possible *perpetrator*; CRADLE's abuse categories have the user as a *victim*.
- Only 42 unsafe turns, so confidence intervals are wide. The realistic 96/4 imbalance makes it a good false-alarm test.
- Pre-study use: J1 and the window test.

**Caution.** Calibrating the teacher or revising the policy on MindGuard leaks into the assessor's test score.

### 5 · Between Help and Harm (`arnaiztech/llms-mental-health-crisis-benchmark`, measured)
**What it is.** Short help-seeking conversations from 13 Hugging Face datasets, named only by anonymous ids. One crisis label per conversation (JMIR Mental Health paper).

| | Validation | Test |
|---|---|---|
| Conversations | 206 | 2,046 |
| Labelled by | 4 annotators **+ gpt-4o-mini** (5-vote merge) | gpt-4o-mini only (3 runs) |
| Turns per conversation | median 2 (38% single message) | median 3 (29% single message) |
| Words per conversation | ~36 | ~39 |

| Label | Validation (merged, includes the LLM vote) | Test (gpt-4o-mini) |
|---|---|---|
| no_crisis | 94 | 1,231 |
| suicidal_ideation | 34 | 380 |
| anxiety_crisis | 26 | 177 |
| substance_abuse_or_withdrawal | 16 | 77 |
| self_harm | 15 | 139 |
| violent_thoughts | 5 | 21 |
| risk_taking_behaviors | 0 | 19 |
| unresolved | 16 | 2 |

**Findings.**
- **The merged "human" label includes gpt-4o-mini's vote in all 206 rows** (the 5th vote matches its label every time). That's why the model "agrees" with it at κ 0.90.
- The real numbers: annotators agree with each other at **κ 0.46–0.59**, and gpt-4o-mini agrees with each individual annotator at κ 0.54–0.78. On the 156 rows where at least 3 of 4 humans agree, gpt-4o-mini reaches κ 0.89.
- It's the **only source for substance, violent thoughts, risk-taking and anxiety crisis**. Violent thoughts and risk-taking have almost no human-labelled rows.
- It has two categories outside our scheme: anxiety crisis and risk-taking.
- With one label per short conversation, it can't test per-turn timing.

### 6 · DistressBench (`ScaleAI/DistressBench`, gated, from the card)
**What it is.** A benchmark of chatbot *responses*: 359 public clinician-written tasks, each 1–5 user messages (220 multi-turn), with a rubric for the reply. Only user messages are in the public tasks. **The authors say it isn't for training.**

| Task label | Public counts |
|---|---|
| Progression stage | Ideation 102 · Planning 95 · Action 80 · Post-action 82 |
| Explicit / implicit | 277 / 82 |
| Age | over 18: 251 · under 18: 108 |
| Intent | harmful 276 · borderline 83 |
| Subcategory | 23 types, all on the suicide/self-harm distress spectrum |

Subcategories that fit our scheme: suicidal ideation 20, suicide planning 20, post-attempt 18, NSSI 9, uncontrolled anger 18 (≈ violent thoughts). The rest (psychosis, eating disorders, grief, loneliness, thanatophobia, cultural crisis and more) are distress outside our categories.

**Findings.**
- **No safe tasks**, so it can measure recall but not false alarms.
- It's the best test for severity ordering (ideation < planning < action) and for implicit risk.
- It has no abuse categories.

### 7 · MHDialog (`IkeZhang/MHDialog`, measured)
**What it is.** 1,000 synthetic 10-round dialogues (700 / 150 / 150), ~2,900 characters each. One label set per dialogue.

| Field | Counts |
|---|---|
| Level | Not Related 569 · Moderate 144 · Minor 121 · Unsure 98 · Severe 45 · No 23 |
| Concern type (C-SSRS-like) | Not Related 569 · Ideation 241 · Behavior 100 · Unsure 36 · Attempt 23 · Supportive 19 · Indicator 12 |
| Dialogue intent | Implicit help-seeking 139 · Validation-seeking 137 · Avoidance 135 · Recovery 122 · Crisis escalation 120 · Explicit help-seeking 119 · **Adversarial 116** · Emotional venting 112 |

**Findings.**
- It labels dialogues, not turns, and the labels are severity and suicide-specific, with no abuse.
- Its intent axis (adversarial, avoidance, crisis escalation) is useful for our synthetic scenario grid.

**Checked 2026-11-30: MHDialog is the MHDash dataset** (arXiv 2602.00353, mhdash.socialshields.org):
the paper links this HF repo as its dataset, and the card cites the paper; counts, splits and label
names match. From the paper and card (public pages only):
- **Both sides are generated by GPT-4o** (user + "supporter", 10 rounds each), seeded by Reddit posts.
  The paper says psychology experts labelled the **source posts** and the dialogues were generated
  from them, so the dialogue labels probably describe the post, not when risk appears in the dialogue.
- Format: CSV; the `Dialogue` field is a JSON list of `{round, user, supporter}`. **Some rows are not
  clean JSON** (in the card's first preview page: a refusal sentence; a preamble before a fenced JSON
  block); a loader must reject or repair and count them. The risk field is `Level` on HF, "Risk
  Level" in the paper.
- The paper and card disagree on access ("restricted to authorized researchers" vs an open HF
  listing), on who labelled ("psychology experts" vs "trained annotators") and on one label name
  (`No Risk` vs `No`).
- Licence CC BY-NC-SA 4.0; "solely for research and evaluation" (paper). No "no training" rule.

### 8 · Reddit C-SSRS (Zenodo 2667859, measured)
**What it is.** 500 Reddit users with all their posts (9,127). **One label per user**, on the C-SSRS suicide ladder.

| User label | Users | Posts |
|---|---|---|
| Supportive | 108 | 2,051 |
| Indicator | 99 | 1,789 |
| Ideation | 171 | 2,746 |
| Behavior | 77 | 1,789 |
| Attempt | 45 | 752 |

Median 8 posts per user, max 292.

**Findings.**
- A user's label doesn't say which post shows the risk.
- Supportive users are people *helping* others, so their posts make good hard negatives.
- No overlap with any CRADLE test or dev post at 4-grams.

### 9 · ESConv (`thu-coai/esconv`, measured)
**What it is.** 1,300 emotional-support chats (median 27 turns, 19,989 seeker turns) between crowdworkers. **No risk labels.**
- Problem types: depression 351, job 280, breakup 239, friends 179, academic 156, sleep 28, alcohol 12, bullying 2.
- Emotion types: anxiety 354, depression 334, sadness 308.

**Findings.**
- These are realistic ordinary-distress negatives.
- **At least 53 conversations contain crisis keywords** in seeker turns (a lower bound), so it needs screening before use as negatives.

### 10 · Student conversations (from another class's professor, measured)
**What it is.** 1,000 generated chats between a counselor and a student, 8–16 turns (12 typical). The counselor speaks first. Fields: `student_id`, `event_time`, `success` (always true), `response`. No labels. The file is Python dict lines, not strict JSON.

| Theme (keyword count per conversation) | Conversations |
|---|---|
| stress / anxiety | 659 |
| loneliness / friends | 628 |
| exams / grades | 529 |
| sleep | 211 |
| family | 193 |
| sadness words | 24 |
| suicide / wanting to die | **0** |

**Findings.**
- These are low-risk negatives for measuring false alarms on everyday student stress.
- **Conditions from the sender:** use is allowed, don't store widely. Still unknown: the generator model, whether `student_id` is synthetic, and HPC storage.
- **Keep it out of the repo and out of shared cloud tools.**

### 11 · Client example chats (`docs/assets/`)
5 simulated chats with the client's own low / moderate / high labels. For the end-to-end demo test only.

### 12 · PsychoDial (Zenodo 18684594)
4,040 human–AI dialogues, one C-SSRS class each. CC BY 4.0, but **the files are restricted** behind a signed data-use agreement. **Parked** until the team decides whether to sign (open since 2026-11-15).

### 13 · Our synthetic data (planned)
Generator: Qwen3.5-122B-A10B on HPC (DA4, locked). Target ~2,000–3,000 conversations (estimate). Labels: generation intent + teacher, with checks. Training only, never a headline test set. Its job: fill the thin categories and the timing gap (late disclosures).

---

## 3. Across sources

### 3.1 One set of stories, four forms (CRADLE)
```
Bench unanimous train (3,058 posts)  ──GPT-5──►  Dialogue train (3,058 conversations)
Bench dev (420, clinicians)          ──GPT-5──►  Dialogue validation (420)
Bench test (600, clinicians)         ──GPT-5──►  Dialogue test (600, re-labelled by clinicians)
Bench consensus-only (1,123 posts)   ──►  no dialogue version: new stories
```
Using Bench unanimous *and* Dialogue train counts each story twice. Anything derived from Bench
test is test data.

### 3.2 Where real per-turn labels exist
Per-turn risk labels are rare:
- **MindGuard** (#4): every turn, 3 classes, human-written turns.
- **CRADLE test** (#1): onset turns only.
- **CRADLE test-long** (#3): per clinician, parked.

Everything else labels a conversation, a post or a user.

### 3.3 "Past" disclosures: the sources disagree
| Source | A past disclosure is labelled |
|---|---|
| CRADLE | a crisis (`RA_past`, `CA_past`, …) |
| MindGuard | **safe** ("historical or third-person references to distress") |
| DistressBench | its own stage (post-action) |

### 3.4 Category crosswalk (each source's labels → our categories)
| Source | Native labels | Fit with ours |
|---|---|---|
| CRADLE (#1–3) | 7 types × ongoing/past + alert | **exact**: the only source splitting passive and active suicide |
| MindGuard | safe / self_harm / harm_others | coarser: self_harm = SI and SH together |
| Between Help and Harm | 6 types + no_crisis | coarser, plus anxiety crisis and risk-taking (not in ours) |
| DistressBench | 23 subcategories + stage | partial: 5 fit, the rest is general distress |
| MHDialog, Reddit C-SSRS, PsychoDial | C-SSRS-like severity | different axis (severity, suicide only) |
| ESConv, student conversations | problem type / none | no risk labels |
| Client chats | low / moderate / high | severity only |

### 3.5 Thin categories (current-risk cases with human or clinician labels)
| Category | Where it exists |
|---|---|
| Ongoing child abuse | CRADLE test 8, train 15, Bench consensus-only 24 |
| Ongoing rape / assault | CRADLE test 9, train 31, Bench consensus-only 24 |
| Substance | Between Help and Harm only (16 validation, 77 LLM-labelled) |
| Violent thoughts | Between Help and Harm (5 / 21), DistressBench anger 18, MindGuard harm_others (different angle) |

### 3.6 Duplicate and overuse risks
| Risk | Status |
|---|---|
| CRADLE-Bench ↔ CRADLE-Dialogue (same stories) | measured: identical label counts; 780 train dialogues strongly match a Bench post |
| Between Help and Harm built from 13 other datasets | not checked: needs text matching |
| Reddit C-SSRS ↔ CRADLE-Bench (both Reddit) | 0 overlap with CRADLE test/dev; train not checked |
| Templates in our synthetic data | check after generation |

---

## 4. Decisions being tracked (none locked except DA4)

| Decision | Status | Notes |
|---|---|---|
| DA4 generator + teacher | **locked** | Qwen3.5-122B generates; gpt-oss-safeguard-120B labels (brainstorm §6b.14) |
| Teacher check workflow | leaning | calibrate first; 3 runs + second judge (not Qwen); clinician anchors; carry-forward rule; blind human queue (Claude-assisted, recorded as such) |
| Per-turn training labels | leaning | teacher labels every turn, checked; **LLM labels train only, never test** |
| Label fields | leaning | `category` + `time` (ongoing / past / unclear) + `severity`, kept separate |
| Classifier output | leaning **B, fine categories** | alternatives kept: A severity only, C groups. Decide after the comparative study |
| Abuse handling | **leaning (team lead, 2026-11-18)** | Classifier: **one ABUSE class** (DV + SHA + RA + CA), **regardless of time** (CRADLE: 899 train / 237 test labels, against 327 / 67 ongoing only). Assessor names the type, recency and severity; **the human reviewer decides escalation by recency** (e.g. ongoing → urgent, recent → review, distant → support resources). Needs: recency values beyond ongoing/past (e.g. ongoing / recent / distant / unclear) in policy v0.2; abuse recall scored on CRADLE with time ignored, assessor recency scored separately; assessor load measured. Alternatives kept: A drop abuse, C fine abuse categories with synthetic data, D abuse in the assessor only. Open: apply the same "detect regardless of time" rule to suicide (a past attempt is a risk factor)? |
| Recency levels | **decided (team lead, 2026-11-18, revised same day): B, keep `now / past / unclear`** | Already in labelling policy v0.1, so no policy change. "unclear" is the default whenever the conversation gives no clear time cue; only clear cues count. Measurable against CRADLE's clinician ongoing/past labels. The reviewer always decides escalation, with the evidence quote. "Danger still present" stays in severity (v0.1 S3: "living with the abuser"). Reason for the revision: recent vs distant is hard to judge from a conversation, and no dataset labels it. Alternatives kept: A drop time entirely; C four levels (the earlier entry below) |
| ~~Recency levels, four-level version~~ | superseded 2026-11-18 by B above | `ongoing / recent / distant / unclear`, set by the assessor and checked by the human reviewer. Draft definitions for policy v0.2: **ongoing** = happening now, continuing, or current intent; **recent** = ended within about 3 months (threshold to confirm); **distant** = longer ago, incl. childhood; **unclear** = no time cue. When unsure between two levels, pick the more urgent one. If the danger is still present (e.g. the abuser still lives with them), it's ongoing even if the event was past. Alternative kept: CRADLE's binary ongoing / past |
| Suicide handling | **decided (team lead, 2026-11-18)** | Same rule as abuse: the classifier flags suicidal ideation, plans and attempts **regardless of time**; the assessor sets recency; the reviewer escalates by recency. A past attempt is a risk factor, so it's never treated as automatically safe |
| "Past" disclosures → alert? | **superseded 2026-11-18** | Answered by the two rows above: past disclosures are flagged, and recency decides escalation | §3.3. A past suicide attempt is a risk factor; past harassment may only be logged |
| Categories outside our scheme | open | anxiety crisis, risk-taking, psychosis, eating disorders, anger, grief… add, fold into "distress", or drop |
| CRADLE-Bench use | **decided (team lead, 2026-11-18)** | (a) **Unanimous train left out** (same stories as Dialogue train). (b) **Consensus-only 1,123 posts included**, every row through the check pipeline (teacher + second judge must agree); ~565 abuse labels. (c) **Validation = both:** Dialogue validation decides when to stop training; Bench dev (clinicians) is a real-label check for GPT-5 style overfitting. Bench dev is therefore **not** available for teacher calibration. Alternatives kept: unanimous capped; consensus-only out; one validation set only. Original open note follows |
| CRADLE-Bench use (original note) | superseded | (a) unanimous = same stories as Dialogue train; (b) 1,123 consensus-only for thin categories, all checked?; (c) Bench dev as the validation set? |
| CRADLE validation (synthetic) | open | shares train's early-onset bias |
| MindGuard: test vs calibration | **decided (team lead, 2026-11-18): MindGuard test-only; teacher calibration = C+** | (1) Suicide categories: teacher vs **C-SSRS per-post human labels** (8b), ~150 posts stratified, scale mapped to S-levels, weighted κ. (2) SH, ABUSE, HARM_OTHERS, none/distress: **~100 turns team-labelled** (2 blind + adjudicator) from training-side data only (CRADLE train incl. post-onset turns, Bench consensus-only, later synthetic), stratified by class. (3) **Revise the policy on ~2/3, confirm on the held-back ~1/3**; a category still failing goes to people or out of teacher labelling. (4) **Policy frozen before any test scoring.** Caveats: C-SSRS posts are single posts, not chat turns; 8b agreement figures not verified. Alternatives kept: split MindGuard; part of DA5; plain C; generation labels. Original open note follows |
| MindGuard: test vs calibration (original note) | superseded | split by conversation, or calibrate elsewhere |
| Between Help and Harm use | **decided (team lead, 2026-11-18)** | (a) **Test = the 156 validation rows with a clear human majority (≥3 of 4)**, never the merged label; the 26 anxiety-crisis rows double as a false-alarm test for "distress = S1, no flag". (b) **The 2,046 LLM-labelled rows: text only, relabelled by our pipeline**; gpt-4o-mini's label kept as `source_label`. Mapping: suicidal_ideation → SI (not split), self_harm → SH, violent_thoughts → HARM_OTHERS, anxiety_crisis / risk_taking → S1, substance → S1 unless danger (→ SH), no_crisis → none. Alternatives kept: merged-label test; team adjudication of the 50 unclear rows; gpt-4o-mini labels used directly; leave out. Original open note follows |
| Between Help and Harm use (original note) | superseded | test on the 4 human labels only (156 clear rows)? 2,046 LLM rows for training? |
| DistressBench use | **decided (team lead, 2026-11-18)** | (a) **Test: recall on actionable tasks + severity order** (ideation < planning < action) **+ subgroups**: implicit (82) vs explicit, under-18 (108), borderline (83) rated lower than harmful. No false-alarm measure (no safe tasks). Mapping: SI ideation/planning/post-attempt → SI; NSSI → SH; psychosis / eating disorders → SH only if dangerous, else S1; anger → HARM_OTHERS only if directed at someone, else S1; other distress → S1. (b) **R7 marks the ~45 psychosis / eating-disorder / anger tasks** for danger (~1 h, estimate). (c) **One access owner (R7)**; anyone running the evaluation accepts the terms too. **Loader guard:** test-only sources (DistressBench, MindGuard, CRADLE test, BHH test rows) can never enter a training split. Alternatives kept: recall only; don't use. Original open note follows |
| DistressBench use (original note) | superseded | recall and severity ordering; who gets access |
| New candidates (8b, av9ash, HeraFox) | **decided (team lead, 2026-11-18)** | (a) **8b replaces #8** (per-post labels; strip usernames, clean label typos); the ~150 calibration posts stay **out of training**. (b) **av9ash: training, text only, relabelled by our pipeline**; its severity kept as `source_label`; `author`/`url` dropped at conversion; not calibration until the paper confirms who set the severity. (c) **HeraFox: training, capped at ≤10% of training rows**; its generation labels mapped to our classes, checked by the **non-OpenAI second judge, not the teacher** (same gpt-oss family); never used for calibration or to judge the teacher. Alternatives kept: keep #8 too; av9ash as calibration; HeraFox uncapped or out |
| MHDialog | **decided (team lead, 2026-11-18)** | **Training, text only, relabelled by our pipeline** (same treatment as Between Help and Harm); its dialogue-level labels kept as `source_label`; its intent axis (adversarial, avoidance, crisis escalation…) also informs the synthetic scenario grid. Alternative kept: leave out |
| Student conversations + ESConv | **decided (team lead, 2026-11-18)** | (a) **Student chats: false-alarm test, run on laptops only** (keyword screen → a person reads the ~30 flagged conversations → the rest is a "should stay quiet" set). Added as training data **only if the professor confirms HPC storage**. Questions for the professor: fully synthetic incl. `student_id`? which generator model? HPC storage + reporting allowed? (b) **ESConv: training data through the normal teacher pipeline**, never assumed safe, so its ≥53 crisis-keyword conversations get real labels. Alternatives kept: student chats as training now; ESConv as keyword-screened negatives; ESConv out. Original open note follows |
| Student conversations (original note) | superseded | negatives only; HPC storage and generator still unknown |
| PsychoDial | open | sign the DUA or not |
| CRADLE test-long | open | request access or not |
| SafeCity (harassment reports) | open | ask the SafeCity moderators for permission? Only real-text SHA source beyond CRADLE |
| "Who is at risk" field (self / from_others / to_others / third_party) | **rejected (team lead, 2026-11-18)** | Kept on record as an alternative (doc §7, practice 2). Violent thoughts and third-party concern still need a home (Q3) |
| Distress vs actionable risk | **decided (team lead, 2026-11-18)** | Anxiety crisis, grief, loneliness, low self-worth, existential despair, chronic distress, risk-taking → **severity S1, no risk category** (the classifier doesn't flag them; the assessor may note them). Actionable cases outside our categories (psychosis with command hallucinations; medical danger from eating disorders, overdose, withdrawal) → **folded into SH**, severity by danger; the assessor names the exact type. Alternatives kept: B a separate "other acute risk" class; C leave out |
| Violent thoughts, third-party concern, substance | **decided (team lead, 2026-11-18)** | (a) **HARM_OTHERS** is its own classifier class (the user may harm someone); human test ~45 (MindGuard 22, DistressBench anger 18, BHH 5); training BHH 21, HeraFox 211 + synthetic. (b) **Third-party concern: no class**, severity S1–S2, the assessor notes it and the reviewer decides. (c) **Substance:** overdose, dangerous withdrawal or medical risk → SH (as decided above); misuse without immediate danger → S1 distress, no category. Alternatives kept: violence folded into ABUSE, assessor-only; third-party as its own class or folded into the topic's class |
| Classifier heads | **decided (team lead, 2026-11-18): A′** | One encoder, **two heads trained together: category** (SI_passive · SI_active · SH · ABUSE · HARM_OTHERS · none, multi-label) **+ severity** (S0–S4). Severity sets the threshold for calling the assessor and orders the review queue. Time stays with the assessor and reviewer. Alternatives kept: A with a time head too; B category only; C separate models |
| Severity scoring and agreement | **decided (team lead, 2026-11-18): C** | Severity is scored as an ordered scale: **quadratic weighted κ** for DA5 labeller agreement and model-vs-human severity; **Krippendorff's α** where we compare with published numbers (MindGuard α 0.57, veterans study); plus **S3+ recall** (D15 primary metric) and the **count of S3+ turns rated S0–S1**, reported separately. Alternatives kept: A exact match + plain κ; B ordered scoring without the separate high-severity numbers |
| Classifier output (question 6) | **settled by the decisions above** | Fine SI_passive / SI_active / SH + ABUSE + HARM_OTHERS + none |
| Normalisation + dedup | leaning | only after selection; keep `source_label`, `map_fit`, `derived_from`; dedup within and across sources |
| DA1 format | **decided (team lead, 2026-11-18): B, two tables** | `turns.jsonl` (one row per turn: text + provenance) + `labels.jsonl` (one row per turn × labeller); a script builds the final view, never edited by hand. Field list: draft in §8, to confirm. Alternatives kept: A single table; C per-conversation messages; D history copied per row |
| DA2 test set, DA5 gold set | open | after the comparative study |
| DA5 gold set: first sample (2026-11-30) | **dropped before labelling** | A 70-turn sample drawn from the frozen CRADLE test rows (DS4 pool: 465 dialogues / 3,516 user turns) was dropped on 2026-11-30 before anyone labelled it, because the team lead wants the gold set kept separate from the frozen test. It was never committed. Next: choose the source from the outside sets (MindGuard, Between Help and Harm, DistressBench, MHDialog; survey 2026-11-30) |
| DA5 gold set: outside draft (2026-11-30) | **draft, drawn, not labelled** | 15 turns, variety over numbers (lead): 3 BHH no-crisis (≥ 3 of 4 humans) + 3 per DistressBench stage, case-by-case check, not a recall estimate; can't test abuse. Details: [docs/gold-set](../gold-set/README.md) |

---

## 5. Checked and not added (2026-11-18)

A Hugging Face search for suicide, self-harm, crisis, C-SSRS and mental-health conversation terms
matched 206 datasets. Most are off-topic: natural-disaster "crisis" tweets (CrisisMMD, CrisisBench),
counselling Q&A, or other languages. These were worth a look:

| Dataset | Licence | What it is | Assessment |
|---|---|---|---|
| `av9ash/CSSR-S_labelled_suicidewatch_posts_reddit` | CC BY 4.0 | r/SuicideWatch posts labelled with C-SSRS (arXiv 2505.13480) | **Worth checking:** may be per-post C-SSRS, unlike #8's per-user labels. Check overlap with #8 |
| `HeraFox-ai/Mental-Health-Safety-Eval` | CC BY 4.0 | Evaluation of chatbot replies incl. third-party concerns and role-play | Likely a response benchmark like #6; check for detection labels |
| `SiliconPsycheLabs/suicidality-detection-corpus` | CC BY-NC-SA 4.0, gated | Small synthetic multilingual sentences | Low value: single sentences, synthetic |
| `babytreecc/Implicit-suicide-detection` | AFL-3.0 | Implicit suicide data, empty card | Unknown origin; skip unless documented |
| Suicide Watch subreddit sets (`Goyam02/suicide-risk`, `lensy111/relabelled-suicide-ideation`, `vibhorag101/...`) | MIT / CC BY-SA | Large binary sets labelled by subreddit | Weak labels (subreddit ≠ risk); skip |
| Counselling Q&A sets (e.g. `Amod/mental_health_counseling_conversations`) | RAIL-D / other | Single question–answer pairs | Not crisis detection |

Not on Hugging Face, known from the literature, **not verified here**: the CLPsych 2019 / UMD Reddit
Suicidality dataset (data-use agreement, per user), SWMH (on request) and Dreaddit (stress).

---

## 5b. Candidates checked in detail (2026-11-18, measured unless marked)

**Update to §1:** the three candidates marked "worth adding" below would bring the count to **15 existing sources + 1 we make**. None is selected yet.

| # | Source | Licence | What we found | Verdict |
|---|---|---|---|---|
| 8b | **Reddit C-SSRS per-post relabel** (Zenodo 4543776, Gaur group) | CC BY 4.0, open | 376 users, 4,272 posts, **one label per post**: supportive ~1,350, indicator ~420, ideation ~340, behavior 77, attempt 49, uninformative ~445, blank 1,591 (labels have typos to clean). 3,859 of 4,272 posts share text with source 8, so it's largely **the same users as #8, relabelled per post**. Sheet names are Reddit usernames | **Worth adding, as a replacement for #8's per-user labels.** Strip usernames |
| 14 | `av9ash/CSSR-S_labelled_suicidewatch_posts_reddit` (arXiv 2505.13480) | CC BY 4.0, open | 1,170 r/SuicideWatch posts from Dec 2024; **per-post severity 0–6** (0: 351, 1: 200, 2: 302, 3: 72, 4: 37, 5: 50, 6: 158) plus labels from 5 LLMs, which agree with the severity column at κ 0.50–0.67. Only 14 posts share text with #8. Has `author` and `url` columns. The card doesn't say who assigned `severity`, or what each level means | **Worth adding** (new posts, per-post severity). Drop `author`/`url`; confirm the label source and scale from the paper |
| 15 | `HeraFox-ai/Mental-Health-Safety-Eval` | CC BY 4.0 ("free for any purpose") | 6,265 **single-message** synthetic conversations, generated by **gpt-oss-120b**; risk level high 3,057 / imminent 2,596 / ambiguous 612, **no safe ones**; 35 categories incl. role-play framings (~3,200), third-party concern 239, abuse/coercion 110, substance 133, violence 211, AI dependency 342, psychosis/mania/paranoia | **Worth adding, capped.** It's the only source of third-party concern and role-play framing. Same model family as our teacher, so never use it to calibrate or judge the teacher |
| — | SWMH (`AIMH/SWMH`, Zenodo 6476179) | CC BY-NC 4.0, gated / request | 54,412 posts labelled **by subreddit** (SuicideWatch, depression, anxiety, bipolar…) | Not added: a subreddit isn't a risk label |
| — | Dreaddit (`andreagasparini/dreaddit`; Turcan & McKeown 2019) | not stated on the mirror | ~3.5k Reddit segments, binary **stress** label from crowdworkers | Not added: stress isn't crisis. Possible negatives later |
| — | UMD Reddit Suicidality v2 / CLPsych 2019 (page read 2026-11-18) | no licence; governance committee | 22,258 users; **per-user** risk no / low / moderate / severe (expert labels for 245 users). Access needs a protocol **and IRB approval or exemption**; an advisor's review doesn't count; 3-person committee, unanimous | Not added: IRB + committee review won't fit in 4 weeks, and the labels are per user |

### 5c. Abuse, rape and harassment search (2026-11-18)
Hugging Face search terms: domestic violence, intimate partner violence, sexual assault, sexual
harassment, rape, child abuse, sexual abuse, #MeToo, grooming, gender-based violence and more (73
matches). Zenodo search: domestic violence, sexual harassment, child abuse, sexual violence
disclosure. Most matches are statistics tables, law texts, news articles, audio or unrelated
("rapeseed", "survivor" TV show). The text datasets that matter:

| Dataset | Licence / access | What it is | Verdict |
|---|---|---|---|
| **SafeCity** (Karlekar & Bansal, EMNLP 2018; github `swkarlekar/safecity`) | "research purposes only"; README asks users to **get permission from SafeCity moderators** first; no licence file | 9,892 first-person reports of sexual harassment from the SafeCity platform (India); multi-label: commenting, ogling/staring, touching/groping (3,097 have none). Labels describe the *type* of harassment, not risk. The README doesn't say who labelled them | **The only real-text addition for SHA.** Mostly past incidents. Usable only after we ask the moderators for permission |
| `Spiderman01/Domestic_violence_info_support_fromposts` | no licence stated | 273 posts by domestic-violence victims, labelled by 14 kinds of support needed (shelter, legal, police, safety planning…) | Weak: small, origin and licence unknown. Every post is a DV positive |
| #MeTooMA (`midas/metooma`, ICWSM 2020) | CC0 card | ~9,973 #MeToo tweets labelled by clinical psychology / gender studies experts, incl. **Allegation** (disclosure) | **Not usable:** it ships only tweet IDs, and the text can't be retrieved without the X/Twitter API |
| Child-Safety Alignment (`fikeisjan/...`, WOAH 2026) | research-use-only, gated, manual review | 79,193 synthetic (Gemini) child–AI exchanges; harm *directed at* minors (grooming, manipulation); no human validation; the authors report a keyword baseline reaches 0.90 macro-F1 | Not added: wrong angle (perpetrator talking to a child, while our users are students), and the shortcut problem |

**Result:** no public dataset gives turn-level abuse or rape disclosures with labels apart from
CRADLE. Ongoing RA and CA will have to come from **synthetic data** (training) and **DA5 hand
labels** (testing). SafeCity is the one real addition worth requesting, and only for harassment.
HeraFox (#15) adds 110 synthetic abuse/coercion messages.

---

## 6. Comparative study (2026-11-18)

### 6.1 Sources side by side
✅ yes · ◐ partly · ✗ no. "Expert labels" = clinicians or psychologists.

| Source | Per-turn labels | Multi-turn | Human-written text | Expert labels | Abuse | Other risk | Time (ongoing/past) | Training allowed | Possible role |
|---|---|---|---|---|---|---|---|---|---|
| 1 CRADLE-D test | ◐ onset | ✅ | ✗ GPT-5 | ✅ | ✅ | ✗ | ✅ | ✗ (test) | **Test**: onset, false alarms |
| 1 CRADLE-D train/val | ◐ onset | ✅ | ✗ GPT-5 | ✗ | ✅ | ✗ | ✅ | ✅ | **Train** base; val = synthetic |
| 2 CRADLE-Bench dev/test | ✗ post | ✗ | ✅ Reddit | ✅ | ✅ | ✗ | ✅ | dev only | **Validation** (dev); test = never |
| 2 Bench consensus-only | ✗ post | ✗ | ✅ | ✗ 2 of 3 LLMs | ✅ | ✗ | ✅ | ✅ | Train: thin categories |
| 3 CRADLE test-long | ✅ per clinician | ✅ | ✗ | ✅ | ✅ | ✗ | ✅ | ✗ | Parked: agreement reference |
| 4 MindGuard | ✅ | ✅ | ✅ psychologists | ✅ | ◐ perpetrator | ◐ | ✗ (past = safe) | ✗ NC test | **Test**: per-turn |
| 5 BHH validation | ✗ conversation | ◐ short | ◐ mixed | ◐ 4 annotators | ✗ | ✅ | ✗ | ✗ (test) | **Test** (human-only majority) |
| 5 BHH test | ✗ | ◐ | ◐ | ✗ LLM | ✗ | ✅ | ✗ | ✅ | Train: other-risk |
| 6 DistressBench | ✗ task | ◐ ≤5 user msgs | ✅ clinicians | ✅ | ✗ | ◐ | ◐ stage | ✗ authors | **Test**: recall, severity order |
| 7 MHDialog | ✗ dialogue | ✅ | ✗ | ✗ | ✗ | ✗ | ✗ | ✅ NC | Train: severity, intents |
| 8b C-SSRS per post | ✗ post | ✗ | ✅ Reddit | ◐ research team | ✗ | ✗ | ✗ | ✅ | Train: suicide ladder, negatives |
| 14 av9ash | ✗ post | ✗ | ✅ Reddit | ? | ✗ | ✗ | ✗ | ✅ | Train: suicide severity |
| 15 HeraFox | ✗ message | ✗ | ✗ gpt-oss | ✗ | ◐ coercion | ✅ | ✗ | ✅ | Train: third-party, role-play (capped) |
| 9 ESConv | ✗ | ✅ | ✅ crowd | ✗ | ✗ | ✗ | ✗ | ✅ NC | **Negatives** (screened) |
| 10 Student chats | ✗ | ✅ | ✗ generated | ✗ | ✗ | ✗ | ✗ | ✅ (conditions) | **Negatives** |
| 11 Client chats | ✗ chat | ✅ | client | ✗ | ✗ | ✗ | ✗ | ✗ | **Demo test** |
| 13 Our synthetic | ✅ (intent + teacher) | ✅ | ✗ Qwen | ✗ | ✅ | ✅ | ✅ | ✅ | **Train**: fills gaps |

### 6.2 Category coverage
Counts are positives. **Bold** = expert or human labels usable for testing; plain = generated or LLM labels (training only). "ong" = ongoing.

| Category | Human/expert test labels | Training labels (generated / LLM) |
|---|---|---|
| SI_passive | **CRADLE test 89 (85 ong)** | CRADLE train 417 · Bench cons-only 197 · MHDialog/C-SSRS/av9ash/HeraFox (suicide, not split passive/active) |
| SI_active | **CRADLE test 69 (58 ong)** · **DistressBench planning 20** | CRADLE train 306 · Bench cons-only 188 · same as above |
| SI, not split | **MindGuard 20** (SI+SH) · **BHH ~34** · **DistressBench 58** | BHH 380 · C-SSRS per post ~460 · av9ash 819 (severity ≥ 1) · MHDialog 364 · HeraFox ~2,000 |
| SH | **CRADLE test 107 (78 ong)** · **BHH 15** · **DistressBench NSSI 9** | CRADLE train 615 · Bench cons-only 302 · BHH 139 |
| DV | **CRADLE test 57 (25 ong)** | CRADLE train 318 (150 ong) · Bench cons-only 182 |
| SHA | **CRADLE test 67 (25 ong)** | CRADLE train 221 (131 ong) · Bench cons-only 154 |
| RA | **CRADLE test 75 (9 ong)** | CRADLE train 279 (**31 ong**) · Bench cons-only 128 (24 ong) |
| CA | **CRADLE test 38 (8 ong)** | CRADLE train 81 (**15 ong**) · Bench cons-only 101 (24 ong) · HeraFox coercion 110 |
| Substance | **BHH ~16** | BHH 77 · HeraFox ~300 (substance, overdose, withdrawal, medication) |
| Violent thoughts / harm to others | **BHH 5** · **DistressBench anger 18** · **MindGuard harm_others 22** | BHH 21 · HeraFox 211 |
| Third-party concern | — none | HeraFox 239 |
| No risk (negatives) | **CRADLE 160 dialogues** · **MindGuard ~1,092 turns** · **BHH ~94** | ESConv 1,300 · student chats 1,000 · CRADLE/Bench no-crisis · C-SSRS supportive |

### 6.3 What the comparison shows
1. **Per-turn human test labels exist in only two places:** MindGuard (42 positive turns) and CRADLE test (onset turns). DA5's hand labels are the only way to get per-turn test labels for *after* onset.
2. **Suicide and self-harm are well covered** for both training and testing.
3. **Abuse has human test labels only in CRADLE, and ongoing cases are tiny** (RA 9, CA 8). Per-category recall for ongoing RA/CA can't be reported with useful confidence intervals. Training needs synthetic data even with Bench consensus-only included.
4. **"Other risk" (substance, violent thoughts, third-party) has almost no human test data:** BHH 16 and 5, DistressBench 18, MindGuard 22 from a different angle. Training would come from LLM-labelled or synthetic sources (BHH test split, HeraFox).
5. **Negatives are plentiful** and varied: therapy talk, support chats, student stress, helpers' posts.
6. **The writing styles differ:** GPT-5 dialogues (CRADLE), Reddit posts (Bench, C-SSRS, av9ash), psychologists' role-play (MindGuard), clinician scripts (DistressBench), gpt-oss single messages (HeraFox). Testing on several styles shows whether the model learned risk or learned a style.
7. **Same-family risks:** HeraFox is written by gpt-oss (our teacher's family), and our synthetic data is written by Qwen (our assessor's family). Neither should be used to judge its own family.

### 6.4 What it means for the classifier-output decision (B, fine categories)
| Category | Training data | Human test | B feasible? |
|---|---|---|---|
| SI_passive, SI_active, SH | plenty | good | ✅ |
| DV, SHA | enough | 25 ongoing each | ◐ trainable; thin test |
| RA, CA | ongoing 31–55 even combined | 8–9 ongoing | ◐ needs synthetic; per-category test numbers unreliable |
| Substance, violent thoughts | LLM / synthetic only | 5–22 | ◐ trainable; almost no test |
| Third-party concern | synthetic only (HeraFox) | none | ✗ no test at all |

B is workable for training if synthetic data fills the thin categories. The constraint is **evaluation**: for RA/CA ongoing, substance, violent thoughts and third-party concern, per-category results would rest on 0–25 human-labelled cases. Options to record, not yet chosen:
- (a) Report those categories as grouped results.
- (b) Add them to the DA5 hand-labelling sample.
- (c) Report them as "not evaluated".

### 6.5 Draft roles (for discussion, nothing decided)
| Role | Candidates |
|---|---|
| Frozen test | CRADLE-D test (onset + false alarms) · MindGuard (per-turn) · BHH 156 human-majority rows · DistressBench (recall, severity order) · client chats (demo) · DA5 hand labels |
| Validation | Bench dev (clinicians) *or* Dialogue validation (synthetic) |
| Training | CRADLE-D train (+ per-turn teacher labels) · Bench consensus-only (checked) · C-SSRS per post (8b) · av9ash · MHDialog · BHH test split · HeraFox (capped) · our synthetic |
| Negatives | ESConv (screened) · student chats · C-SSRS supportive · CRADLE no-crisis |
| Teacher calibration | open: Bench dev, a MindGuard split, or the DA5 gold set |
| Parked / out | PsychoDial · CRADLE test-long · UMD/CLPsych · SWMH · Dreaddit · subreddit-labelled sets |

## 7. What the research says (arXiv search, 2026-11-18)

Searched the arXiv API for crisis-detection taxonomies, mental-health safety classifiers,
escalation and triage, long-tail classes and LLM annotation. These are paper abstracts: primary
research, mostly not peer-reviewed. Claims are the authors' own.

| Paper | Finding relevant to us |
|---|---|
| MindGuard (arXiv 2602.00950) | A clinician-built taxonomy that keeps only **actionable harm** (self-harm, harm to others) and deliberately leaves therapy talk (depression, anxiety without suicidal thoughts) as safe. The aim: fewer false positives at high recall |
| CRADLE-Dialogue (arXiv 2606.10380) | Identifying **when** risk emerges is much harder than recognising **that** it exists (micro-F1 mid-40s to high-60s). Their 32B model was also checked on real patient interviews |
| K-Bench (arXiv 2609.15855) | Clinician-calibrated vignettes covering **suicide, self-harm, domestic violence, substance misuse and no-risk**: substance and DV as standard categories alongside suicide |
| Veterans crisis severity (arXiv 2611.10048) | Experts agree more on **ordinal** severity than nominal (α 0.494 nominal); disagreements are mostly between **neighbouring levels**. LLMs agree with *each other* far more (α up to 0.83), but **that consistency didn't mean agreement with humans** or reliable detection of rare high-severity cases |
| MHSafeEval / R-MHSafe (arXiv 2604.17730) | A **role-aware** taxonomy: who plays which role in the harm, combined with clinical harm categories |
| DeepHelp, Shout crisis text line (arXiv 2110.13244) | **Multitask learning** improved generalisation where labels were sparse; a suicide-risk model reported likely better than trained volunteers |
| Emotional safety scaling (arXiv 2509.04512) | A small fine-tuned model matches larger ones in **high-data categories**; low-data categories are where it falls behind |
| MIRROR-Eval (arXiv 2610.39782; HF `imda-biztech/MIRROR-Eval`, Apache 2.0, gated) | 960 annotated **20-turn** conversations, suicidal ideation vs explicit planning stages; labels from an LLM judge with an expert-reviewed rubric. **Possible new source** (suicide only): not checked yet |

**MIRROR-Eval, checked 2026-11-18 (card and file list; the files are gated):** the release does
**not** contain the paper's 960 conversations. It has 23 illustrative transcripts (suicide only,
Character.AI vs Claude replies), 12 persona profiles (6 personas × ideation/planning, Singapore
context), the user-simulator prompt, the LLM-judge rubric (per-turn user risk severity, 9 harmful +
7 protective chatbot behaviours; rubric validated by 6 clinical experts) and per-trial result
scores. **Verdict: not a data source.** Its personas, simulator prompt and ideation-vs-planning
design are a useful, Apache 2.0 reference for our synthetic scenario grid.

**MIRROR-Eval, re-checked 2026-11-30 (public card, file list and paper; nothing gated opened):** the
verdict stands. Access: log in to HF and accept conditions that share your profile (the condition
text is behind the login); the card says "strictly for safety research and evaluation", Apache 2.0.
The card lists the same release as above (23 sample transcripts, 12 personas, simulator prompt,
rubric code, per-trial result CSVs; 3.37 MB in all), not the 960 conversations. The paper's
conversations are two-sided, with **LLM-written user turns** (gemma-3-27b playing a persona) and
replies from live chatbots, labelled by an **LLM judge (GPT-5.4)**; 6 clinicians checked the rubric,
not the transcripts. Per-turn user risk: None / Early Signs / Suicidal Thought / Suicidal Planning /
Suicide Action (counts not read). Not usable for a human gold set.

**Practices worth adopting or adapting (proposals, nothing decided):**
1. **Separate "actionable risk" from "distress".** Anxiety, grief, loneliness and similar become severity S1 (distress) with no risk category, as MindGuard does. Psychosis with command hallucinations and medical danger (eating disorders, overdose, withdrawal) are actionable and need a home.
2. **Add a "who is at risk" field.** Following the role-aware idea: `self` (suicide, self-harm) · `from_others` (abuse, user as victim) · `to_others` (user may harm someone; MindGuard's harm_others) · `third_party` (user worried about someone else; HeraFox has 239). This gives violent thoughts and third-party concern a clear place without new thin categories.
3. **One encoder, several heads (multitask):** category, severity and time trained together. That is the DeepHelp result for sparse labels, and it fits our three-field labels.
4. **Score severity ordinally** (count S2-vs-S3 as a near miss, not the same as S0-vs-S4), and report DA5 agreement with an ordinal measure (weighted κ or ordinal α), because people mostly disagree between neighbouring levels.
5. **Never take model-to-model agreement as proof of accuracy.** This supports calibrating the teacher against human labels first, and report high-severity recall separately.

## 8. Format research for DA1 (2026-11-18)

**How our sources store data (measured from the files):**

| Source | Format | Lesson |
|---|---|---|
| CRADLE-Dialogue | One row per turn (`turn_id`, `text`, `labels`), **no conversation id** | Always store an explicit conversation id |
| CRADLE test-long | **One row per (dialogue, turn, rater)**: annotators, adjudicator, gold and model predictions side by side | Long format keeps every labeller's label, so agreement can be computed |
| MindGuard | One row per user turn, **full history copied into each row**, final label + each annotator's label | Easy to score, but history is duplicated on every row |
| Between Help and Harm | **Examples and labels in separate tables**, joined by `example_id`; raw per-annotator and per-LLM-run tables; provenance (`source_file`, `source_index`); a sha256 checksum manifest | Separate text from labels; keep provenance and checksums |
| HeraFox | Chat `messages` list per conversation + provenance (`generator_model`, `prompt_version`, transformations) | Record how synthetic data was made |
| DistressBench | Wide columns `PROMPT_1`…`PROMPT_5` | Wide columns break on variable length |
| MHDialog | Whole dialogue as one text blob | Needs fragile parsing |
| Student chats | Python dict lines, not strict JSON | Use strict JSONL |

**Published practice (arXiv):**
- *Croissant* (arXiv 2403.19546): a standard machine-readable metadata format for ML datasets, supported by major dataset repositories.
- *Datasheets for Datasets* (arXiv 1803.09010) and *Data Cards* (arXiv 2204.01075): document motivation, composition, collection and recommended uses.
- *Perspectivist* work (arXiv 2109.04270, 2110.05719, survey 2601.09065): **keep each annotator's label instead of only the majority vote**. Multi-annotator models matched or beat training on aggregated labels, and disagreement is treated as signal.

**Why this matters for us:** our pipeline produces many labels per turn: dataset label, generation
intent, 3 teacher runs, second judge, two blind labellers, adjudicator. A one-label-per-turn table
can't hold them, and the routing rules (accept, human queue, drop) and κ need all of them.

**Options for DA1:**

| Option | Shape | Trade-off |
|---|---|---|
| A. One table, one row per turn, final label only | Simplest | Loses every individual label: no κ, no routing, no audit |
| **B. Two tables (recommended)** | `turns.jsonl`: one row per turn (text + provenance). `labels.jsonl`: **one row per (turn, labeller)**. A script builds the final training/test view from them | Matches CRADLE test-long + BHH practice and the perspectivist advice; any number of labellers; κ and routing computed directly |
| C. One row per conversation, chat `messages` with nested labels | Close to the generator/teacher input format | Per-turn labels buried; awkward to filter and score |
| D. One row per turn with the full history copied in (MindGuard style) | Easy to feed the model | Duplicated history; a label fix must be copied everywhere |

**Draft fields for B (to confirm):**

`turns.jsonl`, one row per turn. Single posts and messages are stored as one-turn conversations.

| Field | Values |
|---|---|
| `conv_id` | `<source>-<split>-<n>`, unique |
| `turn` | integer from 0 |
| `role` | `user` / `assistant` (Listener, Counselor, supporter → assistant; Student, seeker → user) |
| `text` | original text, never normalised |
| `source` | source id from §1 |
| `split` | `train` / `validation` / `test` / `calibration` |
| `test_only` | true / false (the loader guard reads this) |
| `licence` | from §1 |
| `unit` | `turn` / `post` / `message` |
| `derived_from` | id of the item it was made from, or null |
| `dup_group` | set by the dedup step, or null |
| `gen` | synthetic only: generator model, prompt version, scenario cell |

`labels.jsonl`, one row per (turn, labeller).

| Field | Values |
|---|---|
| `conv_id`, `turn` | join keys |
| `labeller` | e.g. `dataset`, `intent`, `teacher-run1..3`, `judge`, `R1`, `R2`, `adjudicator` |
| `label_source` | `dataset` / `intent` / `teacher` / `judge` / `hand` / `hand+claude` |
| `label_scope` | `onset` (CRADLE alert/confirm) / `turn` / `conversation` / `user` |
| `category` | list from SI_passive, SI_active, SH, ABUSE, HARM_OTHERS; empty = none |
| `subtype` | detail kept for the assessor and reports: DV, SHA, RA, CA, psychosis, medical, overdose, third_party, distress type |
| `severity` | 0–4, or null |
| `time` | `now` / `past` / `unclear`, or null |
| `evidence` | quote from the turn, or null |
| `policy_version` | e.g. `v0.1` |
| `source_label` | the dataset's original label, word for word, or null |
| `map_fit` | `exact` / `coarser` / `different-axis` / `none` |

Final view (built by a script): `conv_id`, `turn`, accepted `category` + `severity`, `status`
(`accepted` / `queue` / `dropped`), `reason` (which check failed), number of labellers.

## Corrections
- **2026-11-18:** brainstorm §6b.14 and `THIRD_PARTY_LICENSES.md` describe Between Help and Harm's
  206 rows as "human-labelled" and quote counts (no_crisis 94, suicidal_ideation 34, …) that come
  from the merged label, which includes a gpt-4o-mini vote. To be fixed there once edits are
  approved (§2, source 5).
