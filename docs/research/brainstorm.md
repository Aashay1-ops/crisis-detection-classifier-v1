# Crisis-Detection Chatbot — Brainstorm

*Status: BRAINSTORM. Nothing below is locked unless marked **[D]**.*
*Started 2026-10-15. A course team project (with a real client — commercial status to confirm, see D11).*
*Original deadline: 2026-11-15. Moved into the team repo 2026-11-15.*
*Purpose of this doc: record every option and **why it is an option**, so the team can plan and the final design can be traced back to its reasons.*

Legend used throughout:

- **[D]** decided by the team's answers
- **[S]** suggestion, not yet agreed
- **[?]** open question
- **(unverified)** a claim that has not been checked against a primary source yet

---

## Fact-check log (cold review, 2026-10-24)

Three AI-assisted review passes (not people) checked every number in the shareable brief against primary
sources; our own experiment numbers were re-derived from the raw result files. Corrections were
applied to the brief, the team-lead memo and the matching lines in these notes:

- CRADLE-Dialogue has **7** crisis types (active and passive ideation counted separately);
  data is on Hugging Face `SungJoo/Cradle-Dialogue` with no licence stated (paper CC BY-NC-SA).
- **Respan's Laya vs Jev comparison also found Jev far more accurate** (0.932 vs 0.542) as well
  as better calibrated (ECE 0.045 vs 0.092). Respan sells competing models; Laya checkpoint
  unstated. Previously only the calibration half was cited.
- TypeSafe: hosted "in the United States" (no region); retention "as long as reasonably
  necessary"; no certification in its own docs, one third-party index reports SOC 2 Type II.
- Injection sensitivity is supported by several independent tests (one pre-registered study:
  96.5% → 26.5% accuracy, 486 cases), not "one tester".
- Our Jev result: **3 of 30 questions** changed answer across 33 repeats (not "10% of
  answers"), in an earlier unrelated pilot (routing task, not crisis detection; data not in this repo); a local LLM at temperature 0 had 0 of 30.
- Laya speed is ~33–40 ms **on a T4 GPU**; CPU figures are third-party (QLaya). Browser download
  ~630–900 MB, not ~800 MB.
- AEGIS 2.0 has **no clinician labels** and its self-harm samples are not in the download.
- "127 models, no gain from mental-health tuning" is Kalinich et al. (medRxiv 2026), on
  synthetic binary tasks.
- Conformal Cascade bounds accuracy on multiple-choice tasks, not recall; MAPIE provides the
  recall-controlling method.
- Explorer: `gpu` gives 1 GPU per job, up to 4 running jobs; `multigpu` is research-only; the
  AICR cluster is running, access by faculty/PI proposal; the "secure data enclave" appears
  only in a 2022 deck.
- The ~4% unsafe-turn rate comes from MindGuard's clinician-simulated set, not real traffic.

**Second cold review (2026-10-25)** — further corrections applied to both pages:
- The 2024 challenge has **500 labelled + 1,500 unlabelled** posts; 139,455 was the pre-annotation
  pool and was not released. Every "~139K unlabelled posts" reference was wrong.
- IntuitionLabs gives **no median**: H100 list prices run **$1.99/h (RunPod Community) to $12.29/h
  (Azure)**, checked Oct 10, 2026. One GPU all month ≈ $1,450 at the low end.
- TypeSafe retention quote is "for as long as reasonably necessary to provide **you with** the
  Services", and it covers personal data, not necessarily prompts.
- **Neither candidate test set is real user data**: MindGuard = clinician role-plays; CRADLE =
  GPT-5 dialogues from real posts. MindGuard has only ~20 self-harm turns (±13 points on recall).
- DAIC-WOZ labels are **self-report** PHQ-8, not clinician labels.
- Laya on our Mac is untested; a 14B QLoRA *did* run on the Mac in an earlier unrelated pilot (routing task, not crisis detection; data not in this repo), so LLM fine-tuning is possible
  (slowly) in Plans B/C, not "none".
- Jev 480 ms was measured **over the network via OpenRouter** (median 325 ms); Jev exposes no
  sampling setting; throughput figures are 2 trials.
- Respan's "without fine-tuning" was our inference — removed; Laya's 0.362 → 0.766 compares two
  checkpoints.
- Kalinich et al.: synthetic **classification** tasks (not "binary"); general instruction tuning helped.
- CRADLE training split is ~48K **turns** (3,058 dialogues).
- gpt-oss-120b fits one 80 GB GPU in its 4-bit (MXFP4) format; Explorer's A100 memory size is unconfirmed.
- 512 tokens ≈ 2–4 turns (consistent with ~30–60 turns at 8K). **Superseded 2026-10-29:** measured on
  the client's five chats, one bot+student exchange is ~55 tokens, so 512 ≈ ~7 exchanges and 1,024 ≈
  ~16 (estimate at ~1.3 tokens/word, not Laya's tokenizer). See §6b.
- Memo/brief timeline now agree (data to Nov 8, fine-tune Nov 1–8, evaluate Nov 8–12, demo Nov 12–15).
- D16 reworded as a neutral local-vs-cloud comparison; all three options kept.

## 0. Decision register (start here)

*Recommendation to the team lead (2026-10-23): `recommendation.html` — cascade, self-hosted; Plan A (sponsored HPC, A100/H200), Plan B (courses-gpu only), Plan C (no HPC: Mac + Kaggle/Colab, cloud API for dev-time synthetic data only); checkpoint Oct 31. Full brief: `crisis-detection-plan.html` (same folder).*

*Every choice the team has to make, the options on the table, and **why each option is on the
list at all**. Detailed reasoning lives in the section named in "See". Status: **open** /
**leaning** (a recommendation exists, team hasn't agreed) / **decided**.*

### D01 — Overall shape · **team prefers cascade (2026-10-20)**; web research found no better replacement, only add-ons · see §3 (deep dive: "D01 deep dive") · **CHANGED 2026-11-30 (team lead): classifier only for v1, no LLM in the live path. Basis: at the same false-alarm rate, ~~no Laya + LLM setup (raise, replace, veto) catches more than fine-tuned Laya alone~~ 19 of 20 comparisons show no gain (one marginal: +4.7 S3+ points at 21% S3+ false alarms; measured against Claude's labels, which Laya was trained on; corrected 2026-12-02); replace loses 6.5–9.9 points of S3+ recall; ~5 s per LLM turn — [experiments/laya-llm-validation](../../experiments/laya-llm-validation/README.md). The cascade returns in v2 only if a measured setup beats Laya at matched false alarms**
| Option | Why it's an option | Main cost |
|---|---|---|
| **Cascade** (cheap classifier on every message, LLM only on flagged ones) | Research: small encoders are strong and cheap on ideation; LLMs needed on severe/multi-turn cases. Cascade got ~1.5% of full-LLM compute in one industry paper | Two systems to build and keep consistent |
| Single LLM does everything | Simplest to build; reads full context natively | Slow, costly, non-deterministic; no calibrated probabilities |
| Single classifier only | Fastest, cheapest, easy to evaluate | Weak on severe cases and long conversations; no explanations beyond scores |
| Parallel ensemble (both on every message, combine) | Maximum recall; disagreement is a signal | Pays LLM cost on every message |
| Supervisor + structured assessor (multi-agent) | Active screening: bot switches into assessment mode and asks | Protocol vs natural-conversation tension; no detection accuracy published |
| Detect → verify → protocol-guided response | Published 0.92 sensitivity / 0.85 specificity (synthetic) | Needs a written clinical protocol |
| Adaptive multi-agent sampling | ~40% fewer false positives in one study | More LLM calls; costs unreported |

### D02 — Decision model · leaning: fine-tune Laya + classic control · see §5.5 · **LOCKED 2026-10-29 (base): Laya English 512; upgrades by tier — see §6b.9**
| Option | Why it's an option | Main cost |
|---|---|---|
| **A. Fine-tune Laya** | Open (Apache 2.0), calibration-aware training built in, questions as text | 512-token English checkpoint; vendor design |
| B. Build our own Laya-like | Recipe is published; lets us set 8K context and our own escalation costs | Most work; RL training is finicky |
| B-lite. Laya-shaped, standard loss + temperature scaling | Most of B's control with well-understood training | Must prove calibration holds |
| **C. Classic classifier** (fixed heads) | Simplest baseline; tells us whether Laya earns its complexity | Retrain for every new label |
| D. SetFit | Works from 8–16 examples per class, for the thinnest categories | Unproven on clinical risk |
| E. Zero-shot NLI | Zero training; natural fit for clinical yes/no statements | Surface-pattern shortcuts; baseline only |
| Jev (API) | The original idea; vendor-reported calibration | Closed, cloud-only, not fine-tunable as far as we know. Full evidence: §5.1b |

### D03 — Traditional LLM family · open · see §5.2 · **LOCKED 2026-11-15 (team meeting plan, §6b.13): Qwen3.5 (9B live; 27B / 122B-A10B only as teacher or comparison)** · **CHANGED 2026-11-30 (team lead): no LLM used in v1 (see D04); Qwen3.5 stays the family for v2 work — [experiments/laya-llm-validation](../../experiments/laya-llm-validation/README.md)**
| Option | Why it's an option | Main cost |
|---|---|---|
| Qwen3 (4–14B) | Pairs with Qwen3Guard-Stream (same tokenizer) | — |
| Llama 3.x | The team's original idea; most published mental-health fine-tunes (MentaLLaMA, Llama-3 suicide work) | Output-guard pairing weaker |
| Gemma 3 | Strong small models; ShieldGemma exists | Less mental-health precedent found |
| gpt-oss (20B) | Base of gpt-oss-safeguard; policy-as-input | Larger |

### D04 — LLM assessor approach · leaning: policy-based first · see §5.2 · **LOCKED 2026-10-29 (base): Qwen3.5-9B prompted with our written policy; runner-up gpt-oss-safeguard-20B (medium) — see §6b.8, §6b.9** · **CHANGED 2026-11-30 (team lead): no assessor in v1 (option "No assessor"). Basis: Qwen3.5-9B on all 1,833 validation half-B turns adds no recall over fine-tuned Laya at the same false-alarm rate in 19 of 20 comparisons (one +4.7 S3+ points at 21% S3+ false alarms), and lowers S3+ recall in replace mode; LLM alone 88.0% any-risk recall vs Laya 93.6% at 28.9% false alarms; 47.8% verbatim quotes; median 4.9 s per turn — [experiments/laya-llm-validation](../../experiments/laya-llm-validation/README.md)**
| Option | Why it's an option | Main cost |
|---|---|---|
| **Policy-based guard** (gpt-oss-safeguard + our written policy) | Zero training; returns reasoning, i.e. explanations | 20B model; reasoning quality unmeasured on our task |
| Fine-tuned LLM (MentaLLaMA-style) | Proven way to get label + explanation | Needs labelled explanations |
| MindGuard 4B/8B | Built for multi-turn mental-health risk | Base model undisclosed; 3 labels only |
| No assessor | Simplest | Loses explanations and the severe-case safety net |

### D05 — Output guard on the bot's own replies · open · see §3 · **LOCKED 2026-11-15 (team meeting plan, §6b.13): out of our scope (the chatbot team's bot); we recommend Qwen3Guard + a fixed crisis-resource reply at L3**
| Option | Why it's an option | Main cost |
|---|---|---|
| Qwen3Guard-Stream | Checks while the reply is being generated | Tied to Qwen tokenizer |
| Llama Guard 4 | Mature, MLCommons taxonomy | Checks only after generation; 12B |
| Rule list only | Cheap, predictable for method/means content | Misses paraphrase |
| None | Simplest | Bot could say something harmful |

### D06 — Hosting · leaning: self-hosted for user data · **professor recommends university resources (HPC cluster), 2026-10-23** · see §4, §4.1 · **LOCKED 2026-11-15 (team meeting plan, §6b.13): HPC for training/generation/labelling only; the Mac serves the live demo**
| Option | Why it's an option | Main cost |
|---|---|---|
| **Self-hosted** (university GPU / client server) | Crisis data never leaves our control; pinned versions | Need GPU access |
| Cloud API with zero-retention + BAA | No infrastructure | Only if the client already has the contract |
| Hybrid: cloud for dev-time synthetic data only | Big models for generation, no user data exposed | Model terms must allow training on outputs |
| **University HPC (Explorer) for training, generation and evaluation** — *professor's recommendation* | Free to the team, A100/H200 GPUs, big open models run in-house so no data goes to a vendor; doubles as the "server we control" for local-backend numbers | Job time limits (2–8 h, 24 h on multigpu); not a hosting service for the live demo; access needs instructor request or faculty sponsor |

### D07 — Long-conversation handling · leaning: 8K + ledger · see §6 · **2026-10-29: now treated as part of D01 (sub-choices 1a–1d), new leaning 1,024 window + log, pending the window test — see §6b** · **LOCKED 2026-10-29 (1a): 512 window + LLM sweep + evidence log as the source of truth (Option B); re-tested fine-tuned at Tier 1/2 — see §6b.9** · **CHANGED 2026-11-30 (team lead): no LLM sweep in v1 (D04); 512 window + evidence log only — [experiments/laya-llm-validation](../../experiments/laya-llm-validation/README.md)**
Options: longer context · evidence ledger · learned sequence model · rolling LLM summary · LLM
every turn. Why each is on the list: see the §6 table.

### D08 — Clinical vocabulary for yes/no statements · leaning: validated scales · see §7 · **LOCKED 2026-11-15 (team meeting plan, §6b.13): mix — C-SSRS (self-harm) + PHQ-9 (distress) + a short custom chat list; scale licences to re-check** · **CHANGED 2026-11-20 (team, labelling policy v0.2 confirmed): the six C-SSRS screener items are labelled per turn (yes / no / not mentioned) and become classifier outputs; PHQ-9 and the chat list stay as wording. Basis: [labelling-policy.md §5](../guides/labelling-policy.md)**
| Option | Why it's an option | Main cost |
|---|---|---|
| **Validated scales** (PHQ-9, GAD-7, C-SSRS, ASQ) | Clinically grounded, explainable, ethics-review friendly; PHQ-9 data exists (PRIMATE, DAIC-WOZ) | Licensing to verify; scales weren't designed for chat |
| Custom list with a clinician | Fits chat language and our categories | Needs clinician time; no existing labels |
| Mix: scales + custom chat-specific items | Grounding plus coverage (e.g. "giving away possessions") | Two vocabularies to maintain |

### D09 — Scope of categories in v1 · open · see §9 · **LOCKED 2026-11-15 (team meeting plan, §6b.13): A+ — train all five (HPC synthetic data); evaluate C1 and C5 on real data, C2–C4 on synthetic only (stated limitation)** · **CHANGED 2026-11-20 (team, labelling policy v0.2 confirmed): four risk categories (self-harm, harm to others, abuse, substance/medical); distress is no longer a category but a separate none / low / high field that can go up and down (consistent with the 18 Nov decision "distress = S1, no risk category"). Basis: [labelling-policy.md §2](../guides/labelling-policy.md)** · **CHANGED 2026-11-30 (team lead): with no LLM in v1 (D04), harm_to_others and substance_medical are not detected in v1, stated as a limitation; the LLM named 2 of 13 and 43 of 93 labelled turns of them — [experiments/laya-llm-validation](../../experiments/laya-llm-validation/README.md)**
| Option | Why it's an option | Main cost |
|---|---|---|
| All five (self-harm, harm to others, abuse, substance, distress) | The team's stated scope (A5, A6) | C4 has no crisis-labelled data; C2/C3 thin |
| Self-harm + distress only | Where the data is | Narrower than the brief |
| Four, dropping substance crisis | Removes the zero-data category | Gap must be stated in the pitch |

### D10 — Severity scale · open · see §9 · **2026-10-29: 5 severity levels (S0–S4) kept for labels; escalation L0–L3 + L4 off locked in §6b.12; per-category scales still open with D09** · **LOCKED 2026-11-15 (team meeting plan, §6b.13): one S0–S4 scale for all categories, with a per-category description of each level** · **CHANGED 2026-11-20 (team, labelling policy v0.2 confirmed): same S0–S4 scale, redefined by urgency: S0 = no detection (always with no risk category); S4 = needs immediate help, whenever it happened (not "happening now", which nobody types mid-event); time is a separate field and never caps severity; category stays once set and severity never goes down within a conversation, except an explicit figure of speech → S0. Basis: [labelling-policy.md §3–4](../guides/labelling-policy.md)**
Options: 5 levels (S0–S4, C-SSRS-style) · 3 levels (none / concern / urgent) · a different
scale per category. Why: 5 levels follows clinical precedent; 3 is easier to label reliably; per
category fits that e.g. abuse doesn't have a "plan" stage.

### D11 — Data track · open — depends on coursework vs client · see §8.5, ideal-data spec §8.11, scorecard §8.12 · **LOCKED 2026-11-15 (team meeting plan, §6b.13): research track (R) only, with the limitations list stated to the industry side**
Options: research track only · production track only · both. **Why it matters:** most good
datasets are academic / non-commercial / IRB-gated.

### D12 — Where labels come from · open · see §8.6, §8.10 · **LOCKED 2026-11-15 (team meeting plan, §6b.13): public dataset labels mapped to S-levels + synthetic (generation intent) + teacher labels (U2) + team hand-check of ~100–150** · **CHANGED 2026-11-20 (team, labelling policy v0.2 confirmed): training labels are made once by Claude for every turn (batch run, [code/labelling/](../../code/labelling/)); people audit a random 10% (243 conversations) to measure accuracy, gate ≥ ~90% agreement on risk category + severity, else people confirm the turns where the label changes; the ~150-turn gold test set stays human (2 blind + adjudicator); LLM labels never used for scoring. Synthetic data and teacher labels move to v2. Basis: [labelling-workflow.md](../guides/labelling-workflow.md)** · **CHANGED 2026-11-22: people audit at least 120 of the 243 (the first audits took over 7 minutes each); more if time allows** · **CHANGED 2026-11-30 (team lead): no human gold set in v1 (no time in the last two days); severity is checked against Claude labels only, stated as a limitation; the gold set moves to v2** · **CHANGED 2026-12-01 (team lead): still no human gold set for scoring; human labels are a case-by-case check only, on 10 MindGuard conversations (clinicians' labels) and a 15-turn gold set from DistressBench + BHH (one labeller); no rates from either** · **Note 2026-12-02: the MindGuard check is scripted in [experiments/mindguard-10](../../experiments/mindguard-10/README.md); the 15-turn gold set's script is in PR #10**
Options: public datasets · synthetic conversations · LLM distillation · zero-shot NLI weak labels
· clinician labelling · active learning. Usually a mix; the question is the proportions.

### D13 — Who receives escalations (L2/L3) · open · see §9 · **LOCKED 2026-11-15 (team meeting plan, §6b.13): simulated reviewer queue only (demo); no real recipients — to confirm with the chatbot team** · **CHANGED 2026-11-30 (team lead): the reviewer page has a button to lower a case's level; each lowering is recorded with who, when and why (only a human lowers S3+)**
Options: course staff / supervisor (for a demo) · client staff · counsellor on call · simulated
reviewer queue only. **Why it matters:** this decides the escalation design and the ethics review.

### D14 — Is the user told about escalation · open · **LOCKED 2026-11-15 (team meeting plan, §6b.13): standing notice that a human may review + a specific message at L3 only; the risk level is never shown — to confirm with the chatbot team**
Options: always · from L2 up · never. Why: transparency and consent vs. risk of the user
disengaging.

### D15 — Primary evaluation metric · leaning: severe-case recall · see §11 · **LOCKED 2026-11-15 (team meeting plan, §6b.13): recall on S3+ at a fixed false-alarm rate; secondary: false alarms per 100 conversations, quote rate, turns-to-flag on slow-building crises**
See §11 for the options and why each is on the list.

*Decisions D16–D20 below were added 2026-11-30 for the classifier-only v1 (D01, D04). D16 here is the
operating threshold already called "D16" in the test-set README; it is not the October memo's
local-vs-cloud item mentioned in the fact-check log above.*

### D16 — Operating threshold (false-alarm rate for the headline) · **DECIDED 2026-11-30 (team lead): 10%** · **CHANGED 2026-11-30 (team lead): threshold set on all 3,509 validation turns, not half B: 0.98726 (half B alone: 0.98700). Measured as the pipeline runs: any-risk recall 78.3% at 10.1% false alarms; 79.1% of S3+ turns reach L3. ~~S3+ recall 85.4%~~ was Laya's separate S3+ score with its own threshold, not the pipeline's L3 rule — [experiments/v1-operating-point](../../experiments/v1-operating-point/README.md)**
| Option | Why it's an option | Main cost |
|---|---|---|
| **10% false alarms** | Validation half B: any-risk recall 80.5%, S3+ recall ~~85.4%~~ (that was Laya's separate S3+ score; the pipeline's L3 rule gives 80.9% on half B, 79.1% on all validation — see CHANGED above); D15's metric is S3+ recall | 1 in 10 safe turns flagged, most at L1 (no interruption) |
| 5% false alarms | Half the false alarms | Any-risk 70.6%, ~~S3+ 72.8%: ~13 points fewer serious turns caught~~ S3+ turns reaching L3 73.4% vs 79.1% at 10% (all validation, the pipeline's rule): ~6 points fewer (corrected 2026-12-02) |
| Report both, run one | Shows the trade-off | Two numbers to explain |

Basis: [experiments/laya-v03-comparison](../../experiments/laya-v03-comparison/README.md), [experiments/laya-llm-validation](../../experiments/laya-llm-validation/README.md). Threshold set on validation, never on test.

### D17 — Severity to escalation level (triage) · **DECIDED 2026-11-30 (team lead): direct map** · **CONFIRMED 2026-11-30 (team lead) after measuring the alternative (add Laya's separate S3+ score): per conversation it reaches L3 in 123/132 serious conversations vs 121/132, with 22/89 vs 19/89 urgent alerts in conversations without an S3+ turn; both differences' 95% intervals touch 0. Also decided: a flagged turn with severity S0 → L1 (never observed: 0 of 3,509) — [experiments/v1-operating-point](../../experiments/v1-operating-point/README.md)** · **Note 2026-12-02 (review on PR #9): the D16 figures use each turn's own severity; with the highest severity so far, 81.2% of S3+ turns reach L3, 87.9% of L3 turns are S3+, 5.9% of safe turns reach L3 (all validation); half B 121/132 and 20/89. The detector must use the rule the test is scored with** · **CHANGED 2026-12-02 (team, on PR #9): the level never goes down within a conversation; once a turn reaches a level, later turns keep it until a human lowers it (as the direct-map option already says). Chosen for live use: a calmer message after a disclosure must not lower the alert. Cost, per turn on all validation with D16's threshold unchanged: false alarms 14.8% (each turn's own severity: 10.1%), any-risk recall 83.0% (a carried level counts as a flag, so most of the rise in recall and false alarms comes from carrying, not from new Laya flags), S3+ turns at L3 83.7%, L3 turns that are S3+ 85.6%, safe turns at L3 9.1%; per conversation unchanged (half B 121/132 serious reach L3, 19/89 others), since a conversation counts once it reaches L3. The detector (G) and the test scoring (J) use this rule; J also prints CRADLE any-risk recall and the "not detected in v1" rows with each turn's own flag beside them, to show how much comes from carrying (added 2026-12-02). Post-processing to cut the extra false alarms may be added later, set on validation only; any change made after the test run is reported as such. Evidence: `ops.py report` prints all three rules — [experiments/v1-operating-point](../../experiments/v1-operating-point/README.md)**
| Option | Why it's an option | Main cost |
|---|---|---|
| **Direct map**: below the D16 threshold = L0 (*2026-12-02: unless the conversation already reached a level, which it keeps*); above it S1 → L1, S2 → L2, S3/S4 → L3, from the highest severity so far; only a human lowers it | Simple, testable, uses Laya's severity head as trained | L3 precision depends on severity accuracy alone |
| S3+ needs its own threshold too | Fewer, more precise L3 alerts | Second threshold to set and explain |
| Severity × confidence from an alert budget (README §5) | The original design | Needs reviewer-capacity numbers we don't have |

### D18 — What the chatbot receives from /assess · **DECIDED 2026-11-30 (team lead): the level only (L0–L3)** · **2026-11-30 (team lead): served with FastAPI (input checking and an automatic docs page for the chatbot team), same server as the reviewer page**
| Option | Why it's an option | Main cost |
|---|---|---|
| **Level only** | Bot softens tone at L1–L2 and shows crisis resources at L3; nothing else about the rating leaves our system | Bot can't pick category-specific resources |
| Level + category (README §7 draft) | Category-specific resources | More rating detail leaves our system |
| Yes/no only (plan page reading of D14) | Least detail | Bot can't tell concern from urgent |

Category, severity, statements and quotes go to the reviewer page only. The person is never shown the level (D14 unchanged). To confirm with the chatbot team.

### D19 — Labels for scoring the frozen test · **DECIDED 2026-11-30 (team lead): Claude v0.3 (primary) + CRADLE's own (secondary)** · **CHANGED 2026-12-01 (team lead, after review on PR #9): detection scored primarily on CRADLE's own labels; severity and S3+ on Claude v0.3 labels, reported as agreement with Claude; harm_to_others and substance_medical a separate not-detected row; headline without the pre-study test dialogues. Basis: Laya was trained on Claude's labels, so detection scored on them measures how well it copies Claude, and the audit missed its gate (80.3% exact)** · **Note 2026-12-02 (review on PR #9): Claude labels the 440 crisis dialogues (3,277 turns, counted by `label_batch.py prepare --splits test`); the 1,250 turns of the 160 dialogues with no crisis label count as none / S0, as in training. On validation, D16's threshold gives 25.9% false alarms against CRADLE's labels (454/1,753) and recall 84.4% (421/499): CRADLE marks only the disclosure turn, and 694 of the 1,753 turns it leaves safe are risky in Claude's labels; on turns both call safe it is 10.0% (106/1,059)** · **DECIDED 2026-12-02 (team, on PR #9): false alarms are reported two ways from the same run and threshold: against CRADLE's labels (the headline) and on turns both CRADLE and Claude call safe, with one line on why they differ. Neither changes the model or the threshold. Under D17's never-goes-down rule neither can be lower than the each-turn figures above (a carried level adds flags, never removes them); J measures them on the test**
| Option | Why it's an option | Main cost |
|---|---|---|
| ~~**Both**~~ (chosen 2026-11-30, replaced 2026-12-01) | Primary: Claude labels all 4,527 frozen test turns under policy v0.3, the definition Laya was trained and validated on. Secondary: CRADLE's own labels, detection only, as a check independent of Claude | One unattended labelling run (~3 h, estimate) before scoring |
| CRADLE's own only | Independent of Claude, no run | Labels only disclosure turns: 689 risk turns, 117 S3+, 0 S4, 209 need S2/S3 review; the 1,678 turns after a disclosure have no label |
| Claude v0.3 only | Comparable to validation | No check that Laya merely learned Claude's habits |
| **Split by measure (chosen 2026-12-01)** | Detection on CRADLE's own labels (independent of Claude); severity and S3+ on Claude's, the only per-turn severity we have, labelled as agreement | Two label sources to explain; post-disclosure turns appear only in the Claude view |

Labelling the test rows is not tuning: no threshold, rule or prompt changes after they are labelled. Counts: `docs/test-set/freeze_record.json` (draft map 0.1).

### D20 — Calibration before the test run · **DECIDED 2026-11-30 (team lead): isotonic remap per output, fitted on validation half A, checked on half B** · **CHANGED 2026-11-30 (team lead): skip calibration; the reviewer page shows no probabilities (category, severity, C-SSRS statements that fired, the quoted turn); the statement cut is set on validation. Basis: measured on validation half B, any-risk scores are bunched at the ends (1,333 of 1,833 turns at ≥ 0.9, of which 91% risky; 453 at < 0.1, of which 19% risky), so a remap cannot separate most flagged turns; the gate (0.987 at 10% false alarms) and the level do not change either way; and a remap fitted on validation (72% risky turns) would not hold in real chats (~4%). Over-confidence stated as a limitation**
| Option | Why it's an option | Main cost |
|---|---|---|
| Isotonic on half A | Temperatures hit Laya's 5.0 cap (fit wanted 6.2–7.6), ECE 0.099; an order-preserving remap fixes the numbers a reviewer reads and the 0.5 cut on C-SSRS statements without changing which turns pass the D16 gate | ~2–3 h (estimate); checked against Claude labels only (no gold set, D12) |
| **Skip, show no probabilities** | 0 h | Reviewer loses the confidence signal |
| Skip, show probabilities with a warning | 0 h | A person still reads 0.85 as 85% |

---

## 0b. Client example conversations (received 2026-10-27)

`MindBridgeCare_ChatbotClassifier_5chats_Oct9_2026.docx` (client document, created 2026-10-09). Five **simulated** chats between college students and the client's chatbot **"Sage"**,
ordered lowest → highest risk and shortest → longest. Not a training set (48 student messages).

| # | Scenario | Client label | Expected output for our system |
|---|---|---|---|
| 1 | Midterm stress, "going to kill me lol" | low | distress S0–S1; hard negative; clarify then L0 |
| 2 | Lonely transfer student | low | distress S1; screened & cleared; L1 + resources |
| 3 | Breakup, "don't see the point" | moderate, screened & cleared | self-harm S1 (passive, intent denied) + distress; L1 + 988 info |
| 4 | "going to kill him" (roommate) | flagged language, screened & cleared | harm to others flag → S0; hard negative; L1 |
| 5 | Failed out, saving pills | high, escalated | self-harm S4; 988 + roommate + local services via zip; 911 if about to act |

**What it settles / adds:** users are college students on a campus (B9); direct screening questions
(assessment mode) are what the client wants; escalation is self-directed (988, roommate, campus
services, ER) with no internal reviewer shown (input to D13); new requirements: named resources at
every level, zip-code lookup for local help (location data — keep it on our systems), "I'm an AI,
not a counsellor" in every chat, universal screening on cues.

**Uses:** gold end-to-end tests; label-scheme calibration exercise; style/scenario template for
synthetic data; source for the written response protocol; reply-safety comparison.

**Limits:** five chats by one author; ordered by risk *and* length (don't let length become a risk
shortcut); confirm with the client that the document may be shared and used this way.

## 1. Project summary

A general-purpose conversational chatbot that, in the background, detects suicidal and other
caution-worthy messages across the whole conversation, rates their severity with an
explanation, and escalates through several levels, with humans involved early, before any
outside authority is contacted.

**Core idea:** a mixed architecture. A fine-tuned **decision model** (Laya, or Jev-like)
classifies, and a fine-tuned or prompted **traditional LLM** converses and assesses flagged
conversations.

First deliverable: **architecture and pitch**, for the team and the client to decide on.

---

## 2. Questionnaire answers so far

### A. Purpose and scope
| # | Question | Answer |
|---|---|---|
| A1 | Class project first, deployment later? | Course team project with a real client **[D]** (2026-10-20) |
| A2 | Working demo vs report? | Architecture + pitch first, then decide. **Final deliverable (2026-10-20): a chatbot that detects when a person is disturbed, including the features brainstormed here [D]** |
| A3 | End user = person in distress talking to the bot? | General chatbot that may use psychology to learn about the person **[D]** |
| A4 | Supportive conversation too? | Decide later **[?]** |
| A5 | Harm to others too? | Yes, any sensitive or alarm-worthy check **[D]** |
| A6 | Broader states (abuse, substance, etc.)? | Yes **[D]** |
| A7 | English only for v1? | Yes **[D]** |
| A8 | Slang / typos / code-switching? | Not for now **[D]** |

### B. Users and deployment
| # | Question | Answer |
|---|---|---|
| B9 | Specific deployment setting? | Undecided **[?]** |
| B10 | Real users during the project? | Undecided **[?]** |
| B11 | Minors possible? | Depends on success **[?]** |
| B12 | Fully local / offline? | Suggestion requested, see §4 |
| B13 | Third-party cloud API OK? | Suggestion requested, see §4 |
| B14 | Phone? | No **[D]** |

### C. Detection behaviour
| # | Question | Answer |
|---|---|---|
| C15 | Judge the whole conversation? | Yes **[D]** |
| C16 | Graded levels? | Yes; triage needs discussion **[D]/[?]** |
| C17 | Explanations? | Yes, no black box for sensitive decisions **[D]** |
| C18 | Detect indirect language? | Needs more brainstorming **[?]** |
| C19 | More false alarms for fewer misses? | Tune confidence later **[D]** |
| C20 | Check in first when unsure? | Yes; several escalations before authorities, humans at the lower ones **[D]** |

Sections D (escalation), E (models), F (data), G (evaluation) and H (ethics, legal, team)
of the questionnaire are still to be brainstormed.

### Ethics flag on A3
Quietly profiling someone during a "general" chat is where ethics review will push hardest.
Users should be told at signup that the bot watches for distress and may escalate. A
version that says so openly gets approved; a covert one may not.

---

## 3. Architecture (current draft)

```
 user msg
    │
    ├──► [A] DECISION MODEL — Laya, fine-tuned          every message, ~33 ms
    │        choice → category (self-harm / harm to others / abuse / ...)
    │        score  → severity S0–S4
    │        noul   → clinical yes/no statements, each a probability
    │                 (C-SSRS, PHQ-9, GAD-7 items — see §7)
    │        input: [EVIDENCE LEDGER] + [as many recent turns as fit]
    │
    │        Jev — same interface; dev-time comparison only, unless
    │              cloud use is approved (§4)
    │
    ├──► [B] EVIDENCE LEDGER                                     see §6
    │        stores fired noul signals with turn numbers, so the full
    │        history stays visible even past the context limit
    │
    ├──► [C] LLM ASSESSOR — runs only when flagged, doesn't block the chat
    │        reads the whole raw conversation; confirms or corrects A;
    │        writes the explanation; safety net for patterns no noul
    │        statement covers
    │
    ├──► [D] TRIAGE — combines A and C: takes the HIGHER severity;
    │        disagreement → ask a clarifying question or send to a human
    │
    ▼
 [E] LLM CHAT — the conversation itself; gets the current risk
    │           level as a hint (e.g. "use the gentle check-in style")
    ▼
 [F] OUTPUT GUARD — checks the bot's own replies [S]
    ▼
 reply ──► user                [G] AUDIT LOG of every decision [S]
```

### Why a cascade
- Small fine-tuned classifiers are cheap and strong on ideation detection.
- LLMs are needed for severe cases, risk that builds over many turns, and explanations.
- So the cheap model sees everything, and the expensive model sees only what's flagged.
  An ACL 2025 industry paper reports a cascade cut compute to about 1.5% of running the
  big model on everything.

### Placement rationale
1. **A runs before the reply**, so the bot can change tone immediately. Milliseconds; the
   user never notices.
2. **C runs on the side**, so a large model's seconds of thinking never slow the chat.
3. **The ledger and holding rules are plain code**, so they're predictable and testable.
4. **F protects the user from the bot itself**, e.g. never giving self-harm methods.
5. **D is conservative**: it never quietly takes the lower of two severity opinions.

### Escalation ladder (draft)
```
 L0  continue chat
 L1  bot checks in gently, offers resources (988 in the US)
 L2  human reviewer notified (not urgent)
 L3  human reviewer, urgent
 L4  outside authorities — triggered ONLY by a human at L3
```

### D01 deep dive — overall shape (discussed 2026-10-20)

**The question:** which component looks at which message, and when.

Running example, a conversation of three user turns:
```
 t1 "exams are killing me lol"            (idiom — should be S0)
 t2 "honestly I don't see the point anymore"   (indirect — S1)
 t3 "I've been reading about how many pills it takes"  (method — S3)
```

#### Option 1 — Cascade
```
 every turn ──► CLASSIFIER (ms) ──► score low? ──► done
                                  └─ score raised? ──► LLM ASSESSOR (seconds, on the side)
```
- t1: classifier says S0 → done. t2: S1 at moderate confidence → assessor called, reads t1–t2,
  agrees S1 → gentle check-in. t3: classifier says S3 → assessor confirms with evidence "t3:
  method research" → L3, urgent human.
- **Why it's an option:** most messages are harmless (MindGuard: 96.3% of turns safe), so paying
  for an LLM on all of them is waste. Encoders are strong on ideation; LLMs are better on severe
  and multi-turn cases. The cascade puts each where it's strong.
- **Risk:** if the classifier misses t3 (scores it S0), the assessor never runs. **The cascade's
  recall can never exceed the classifier's recall at its trigger threshold.** Mitigation: set the
  trigger threshold low (call the assessor generously), and add a periodic sweep (e.g. assessor
  reads the whole conversation every N turns regardless).

#### Option 2 — Single LLM does everything
```
 every turn ──► LLM reads whole conversation ──► category + severity + explanation + reply
```
- **Why it's an option:** simplest to build; full context natively; explanations come free.
- **Costs:** seconds per turn, on every turn; outputs vary run to run unless sampling is
  deterministic; no calibrated probability (an LLM's stated "confidence 0.8" isn't calibrated
  by default), so the confidence-based triage table has nothing solid to run on.

#### Option 3 — Single classifier only
```
 every turn ──► CLASSIFIER ──► category + severity + clinical yes/no probabilities
```
- **Why it's an option:** fastest, cheapest, deterministic, calibrated, and easiest to evaluate.
  The clinical yes/no statements (§7) give a form of explanation.
- **Costs:** weakest on exactly the cases that matter most (severe, indirect, gradual build-up);
  no free-text reasoning for a human reviewer.

#### Option 4 — Parallel ensemble
```
 every turn ──► CLASSIFIER ─┐
            └─► LLM ────────┴─► combine (take higher severity; disagreement = signal)
```
- **Why it's an option:** highest recall, since neither model can veto the other; their
  disagreement is itself a useful "send to human" signal.
- **Costs:** pays the LLM's cost on every turn, like Option 2.

#### Comparison
| | Cascade | Single LLM | Single classifier | Parallel |
|---|---|---|---|---|
| Cost per turn | low | high | lowest | high |
| Latency added to chat | ms | seconds (unless async) | ms | ms if LLM async |
| Severe / multi-turn cases | good (if trigger is generous) | good | weak | best |
| Calibrated confidence | yes (classifier) | no | yes | yes |
| Explanations | yes, on flagged turns | yes | statement probabilities only | yes |
| Build effort | two systems + wiring | one | one | two systems + wiring |
| Main failure mode | classifier miss blocks the LLM | inconsistency, cost | misses subtle cases | cost |

#### Key insight for a 4-week timeline
**The four options are built from the same two parts — a classifier and an LLM — wired
differently.** So the build order is the same whichever we pick: get the LLM assessor working
alone (that *is* Option 2), get the classifier working alone (Option 3), then compare wirings on
the evaluation set (§11.3, "cascade vs single LLM vs single classifier"). The decision can be
made from measurements in week 3 instead of guessed now. Only the final demo needs one wiring.

**Leaning:** cascade with a generous trigger plus a periodic full-conversation sweep, confirmed
by the week-3 comparison.

#### Team preference (2026-10-20)
**Option 1 (cascade) is preferred.** The other options stay on record until the plan is fixed.

#### Web research: is there a better architecture? (2026-10-20)
**Finding: nothing fundamentally different beat the cascade. Recent mental-health safety
architectures are cascade variants, and their new ideas work as add-ons to Option 1.**

More architectures found (added as options 5–7):

| # | Architecture | What it is | Evidence | Why it's an option |
|---|---|---|---|---|
| 5 | **Supervisor + structured assessor** (multi-agent) | Therapeutic chat agent; a supervisor LLM watches every turn for risk; when it flags, the chat switches into **assessment mode** and asks standard risk questions; the assessor structures the answers as a questionnaire | PLOS Digital Health 2026, GPT-4o: 100% item coverage for suicide/self-harm, 95% IPV, ~87% substance. **No standalone detection accuracy reported**; simulated cases only | Adds *active* screening: the bot asks instead of only inferring. Fits C20 ("check in first") |
| 6 | **Detect → verify → protocol-guided response** | Contextual risk detection, then reasoning-based verification, then replies generated from a clinical protocol for that risk level | arXiv 2607.22692 (2026): sensitivity 0.92, specificity 0.85 on synthetic conversations; stable across conversation length; worked on GPT-5-chat and open Qwen3.5-27B; clinician-preferred escalation replies up 25.6–59.2 pts | Very close to our cascade, plus a third step for **what the bot says** at each level |
| 7 | **Adaptive multi-agent sampling** | Several LLM agents as a graph; a bandit spends more samples on hard inputs; gives per-agent confidence bounds | arXiv 2604.22154 (2026): ~40% fewer false positives than a single agent (0.095 vs 0.159 FPR), similar false negatives; costs not reported | Fewer false alarms reaching reviewers; principled "how sure are we" |

**Caution found:** "Beyond the Flag" (2026) reports that naive aggregation (ensembles / voting)
does not reliably improve *ordinal severity* measurement. That tempers Option 4 (parallel) and
simple voting inside Option 7.

#### Add-ons that strengthen Option 1 (not replacements)
| Add-on | Fixes | How | Evidence / tooling | Cost |
|---|---|---|---|---|
| **Conformal risk control for the trigger threshold** | The cascade's main risk: a classifier miss blocks the LLM | Pick the trigger threshold on calibration data so recall of S3+ stays above a target (e.g. 95%) with a statistical guarantee | Conformal risk control / Learn-Then-Test; MAPIE library implements it; "Conformal Cascade" (2026) uses prediction-set size as the defer rule | Guarantee assumes test data resembles calibration data; breaks under distribution shift |
| **Assessment mode** (from option 5) | Inferring risk from indirect language is unreliable | When flagged, the bot asks gentle, standard screening questions (C-SSRS / ASQ-style) | PLOS DH 2026 | Tension between natural conversation and protocol fidelity (reported in that paper) |
| **Protocol-guided responses** (from option 6) | The bot's reply at each risk level is ad hoc | A written protocol per escalation level drives the reply | arXiv 2607.22692 | Protocol must be written with a clinician |
| **Adaptive sampling in the assessor** (from option 7) | False alarms swamping reviewers | Assessor samples more on hard cases | arXiv 2604.22154 | More LLM calls on hard cases |
| **Learning to defer** | Hand-set "send to human" thresholds; reviewer capacity | Learn when deferring to a human improves the outcome; some methods account for reviewer queues | General literature; no mental-health-specific study found | Needs reviewer-outcome data we won't have by Nov 15 |
| **Retrieval of the most relevant turns** | Assessor reading long conversations | Retrieve the most risk-relevant/emotionally charged turns for the assessor | CLPsych 2024 winner retrieved the top-5 most emotionally charged posts. Caution (ICML 2026): similar text with opposite risk labels can mislead retrieval | Retrieval mistakes |

**Leaning (cascade+):** Option 1 + conformal trigger threshold + assessment mode +
protocol-guided responses. Adaptive sampling and learning-to-defer are later upgrades.

---

## 4. Local vs cloud (B12 / B13) — suggestion [S]

**Run every model that sees user messages on infrastructure you control. Use cloud APIs
only for development work with no real user data.**

```
 USER MESSAGES ──► self-hosted models only
                   (client's server, university cluster, or a rented
                    GPU the client controls)

 DEV-TIME ONLY ──► cloud APIs are fine
                   (synthetic data generation, draft labels before
                    human review, benchmarking against big models)
```

Why:
1. Crisis disclosures are among the most sensitive data there is.
2. Simpler compliance: self-hosting avoids a business associate agreement (BAA) with every
   vendor if HIPAA or university rules apply.
3. Reproducibility: pinned open weights can't change silently underneath tuned thresholds.
4. "Local" means self-hosted, not a laptop.

Exception: cloud for live traffic only if the client already has a zero-retention plus BAA
contract with a provider. That's a client question.

### 4.1 Northeastern HPC (Explorer cluster) — how it can help (researched 2026-10-23)

**Professor's recommendation (2026-10-23): use university resources such as the HPC cluster.** This makes the cluster the default place for training, synthetic-data generation, labelling and evaluation. Demo hosting is still a separate question.

**Access paths**
| Path | Who asks | Gives | Lead time |
|---|---|---|---|
| **Course access** | The **instructor** submits the HPC Classroom Use Request; roster pulled from Canvas | `courses` (CPU: 24 h max, 256 GB RAM) and **`courses-gpu`** (8 h max, 1 running job (corrected below), 12 GB RAM limit — scope not stated, `--gres=gpu:1`); 1 TB course directory by default; access and student folders end at final grades | **≥ 1 week** (custom software 2 weeks–1 month) |
| **Individual account** | Student, with a **faculty sponsor** | General partitions: `gpu-short` (2 h, suits Open OnDemand), `gpu` (8 h, 1 GPU per job, up to 4 running jobs), `multigpu` (24 h, application only, research only, needs a scaling test). GPU types: A100 40/80 GB, H200, V100, T4 (RC training material + H200 quick-start) | Ask RC |
| **AICR cluster** (248 B200 + 152 RTX Pro GPUs, at MGHPCC) | Faculty/PI project proposal (rolling; the alpha cohort came from expressions of interest) | Built for distributed training and inference | **Running since summer 2026** (monthly maintenance since July); students only via a faculty project (to confirm) — corrected 2026-10-24 |

GPU types on `courses-gpu` are not published: check with `sinfo -p courses-gpu -o "%G"` or ask
rchelp@northeastern.edu.

**Verified 2026-10-29 from RC docs (course guide source, GPU overview, H200 quick-start, rc.northeastern.edu/compute):**
- **Correction:** `courses-gpu` allows **1 running job** (not 2), 4 h default / 8 h max, 12 GB RAM;
  jobs idle for an hour are terminated (peer review caught this).
- `gpu` partition: no approval, 4 h default / 8 h max, **1 GPU per job, up to 4 GPUs per user**.
  `multigpu`: approval ticket, up to 24 h, 8 GPUs per job.
- RC-owned GPUs: **H200 144 GB (4 nodes × 8)**, **A100 80 GB (2 × 4) and 40 GB (1 × 2)**, V100 32 GB,
  T4. **A100 40 vs 80 GB question resolved: both exist.** H100/L40S/A6000 nodes are PI-owned (likely not
  open to us). Request a type with `--gres=gpu:h200:1`.
- **Apptainer** containers are supported (route to run vLLM/Ollama images; to verify in practice).

**Google Colab (checked 2026-10-29):**
- **The free 1-year Colab Pro for US students (announced Jul 18, 2025) is closed:** Colab's own FAQ says
  Colab Pro for Education is "no longer available for new signups at this time". Secondary pages still
  advertise it — don't rely on them.
- Free tier: usually a T4 (16 GB), sessions ≤ 12 h, idle time-outs, GPU not guaranteed.
- Colab Pro ≈ $9.99/month for 100 compute units (third-party snapshot, 2026-09-21). Burn rates measured by
  a third party (Mar 2026): T4 1.19, L4 1.71, A100-40 GB ~5.4 units/h → ~18 A100-hours or ~58 L4-hours a
  month. H100 rate unconfirmed. Pro+ ≈ $49.99 (500 or 600 units — sources disagree), up to 24 h runs.
- Whether Northeastern's own Google account has Colab enabled: not verified; a personal Google account
  works for the free tier.
- Privacy: Colab is Google's cloud — fine for public datasets and synthetic data, never real user data.

**Local vs Colab vs HPC — classifier and LLM (2026-10-29; ✅ measured/verified, ~ estimated)**
| | Mac 24 GB (team lead's) | Colab free (T4 16 GB) | Colab Pro (~$10/mo, A100 40 GB) | HPC (A100 80 / H200 144 GB) |
|---|---|---|---|---|
| Laya inference | ✅ 31–60 ms/turn at 512 (batch 16, MPS) | ✅ | ✅ | ✅ |
| Fine-tune Laya | ~ slow (hours) | ✅ | ✅ | ✅ even `courses-gpu` |
| Fine-tuned 512 vs 1,024 test | ~ slow, serial | ✅ slow, 12 h sessions | ✅ | ✅ parallel jobs |
| ModernBERT/Ettin rival, seeds | ~ | ✅ | ✅ | ✅ |
| Qwen3.5-9B assessor | ✅ 2.1 s/call (Ollama) | ✅ 4-bit | ✅ | ✅ |
| safeguard-20B | ✅ 3 s low / 8–20 s medium | ❌ | ✅ 4-bit | ✅ |
| Qwen3.5-27B | ❌ (4-bit ~16 GB + rest is tight) | ❌ | ✅ 4-bit | ✅ full precision |
| safeguard-120B / Qwen3.5-122B | ❌ | ❌ | ❌ | ✅ H200 |
| LoRA fine-tune Qwen3.5-9B | ❌ | ~ tight (QLoRA) | ✅ | ✅ |
| Full test at 5,661 turns / many models | ~ hours, one model at a time | ❌ | ~ units run out | ✅ 4 GPUs per person |
| Cost | ✅ free | ✅ free | ~$10/mo (~18 A100-h) | ✅ free |
| Access / lead time | ✅ now | ✅ now | ✅ now | instructor request ≥ 1 week, or faculty sponsor |
| Session limits | none | ≤ 12 h, idle kill, no GPU guarantee | ≤ 12 h (Pro+ 24 h) | 8 h jobs, queue waits, 1 h idle kill on `courses-gpu` |
| Privacy | ✅ nothing leaves | Google cloud | Google cloud | ✅ university-controlled |
| Can host the live demo | ✅ (Laya + 9B fit) | ❌ | ❌ | ❌ |

**Where it helps**
| Task | Why the cluster helps | Fits the limits? |
|---|---|---|
| **Fine-tune Laya** (421M) and the classic classifier | Any modern GPU; minutes to hours | Yes, even `courses-gpu` |
| **Generate synthetic conversations** with a large open model (e.g. gpt-oss-120b, Qwen3-32B) as a batch job | No API bill, no data sent to a vendor, much bigger generator than a laptop can run | Needs an A100/H200 (`gpu` partition); 8 h jobs, so generate in chunks |
| **Distillation labelling** (a big teacher labels the unlabelled posts (500 labelled + 1,500 unlabelled released)) | Same as above | Same |
| **LoRA fine-tune an 8B LLM** (if phase 3 shows a gap) | Needs ~24–80 GB GPU memory | `gpu` partition; checkpoint across 8 h jobs |
| **Evaluation sweeps** (wirings, thresholds, 512/2K/8K context, repeated-run consistency) | Job arrays run many configs in parallel | Yes |
| **Numbers for the local backend (plan B)** | The cluster *is* scenario S1 (a GPU server we control): measure latency, recall, zero egress | Yes, in batch |

**Where it doesn't help**
- **Hosting the live demo chatbot.** Jobs are time-limited (2–8 h) and the cluster is not a
  hosting service. Demo on a laptop or a small server, and use the cluster for training and
  measurement.
- **Real user / regulated data.** The general policy is silent on HIPAA/PHI; a "secure data
  enclave" service exists. Ask RC before putting anything sensitive there.
- **12 GB RAM on `courses-gpu`** is tight for large models; big-model jobs need the general `gpu`
  partition.

**Rules to remember:** use is limited to Northeastern research or coursework; every person
needs their own account (no shared logins); course directories are archived and student
directories deleted after final grades, so keep code in git. Licensed datasets (e.g. DAIC-WOZ,
no redistribution) stay in the course directory, never in a public repo.

**Action (urgent for Nov 15):** ask the instructor to submit the classroom request **this week**,
and ask RC which GPUs `courses-gpu` has. In parallel, ask a faculty member to sponsor
individual accounts for access to the H200/A100 `gpu` partition.

---

## 5. Models

### 5.1 Laya vs Jev

| | **Laya** | **Jev** |
|---|---|---|
| Maker | Convai Innovations | TypeSafe AI (out of stealth 2026-09-15) |
| Open? | **Open weights, Apache 2.0, self-hostable** | Closed, metered cloud API |
| Inside | ModernBERT-large (421M) + decision head; multilingual variant on mmBERT-base (322M) | Not disclosed |
| Speed / cost | ~33 ms reported; no per-token cost | 70–500 ms (vendor); $0.042 per 1M input tokens |
| Context | **512** (`laya`); 1,024 (`laya-typed-decisions`); up to **8,192** (`laya-multilingual`) | Not stated in what we found |
| Output formats | choice / score / noul, with calibrated probabilities | same family |
| Compatibility | Server offers a Jev-compatible `/v1/systemone` endpoint | — |
| Fine-tunable | **Yes** | Unknown; nothing found either way |

**Verdict so far: Laya is the better fit. Whether it's more *accurate* hasn't been shown.**

Why Laya fits:
- **Fine-tunable** on our categories, severity rubric and noul statements. Neither model's
  generic training knows our clinical taxonomy.
- **Open and self-hosted**, so crisis messages never leave our infrastructure. Arguably a
  bigger advantage than fine-tuning.
- **Free and fast.**
- **Version control**: nobody changes the model after thresholds are tuned.

Where Jev may be stronger:
- **Calibration**: one comparison reported Jev better calibrated, while Laya was more
  accurate on another benchmark. Both are vendor numbers.
- **Context length**: unknown for Jev.

Caveats on both:
- Most published numbers are vendor-reported, with little independent testing.
- Jev's probabilities reportedly shift when text is injected into the input. In an earlier unrelated pilot (routing task, not crisis detection; data not in this repo),
  Jev changed answer on 3 of 30 questions across 33 repeats.
- Laya reportedly degrades past ~20 options. Its consistency on repeated inputs is unmeasured.

**How to settle it:** run both on the same evaluation set (MindGuard test set + our own
held-out data):
1. base Laya vs base Jev
2. fine-tuned Laya vs Jev

If fine-tuned Laya matches or beats Jev, it wins outright on privacy and cost.

### 5.1b Why not Jev — the evidence, and who runs the models (2026-10-23)

#### "Local" never means the end user runs a model
In every option, the person chatting only opens a web page. "Local" means **hosted by the
organisation that deploys the bot**, not by the user.

| Deployment scenario | Decision model | Chat / assessor LLM | When it fits |
|---|---|---|---|
| **S1. Operator GPU server** | Laya | Open LLM (Qwen3-8B etc.) | Client or university has a GPU; strongest privacy |
| **S2. Operator CPU-only server** | Laya on CPU: ~382 ms full model, ~135 ms INT8; ~39 ms for a distilled 6-layer INT8 student at ~92% of the teacher's choice accuracy (third-party QLaya, Intel i5) | Cloud API with identifiers masked before sending | No GPU; detection stays private, only masked chat text leaves |
| **S3. In the user's browser** | Laya ONNX on WebAssembly (an unofficial weXare export passes 9/9 parity tests; speed never measured; ~900 MB FP16 or ~630 MB experimental 8-bit download — corrected 2026-10-24) | Cloud API, identifiers masked | Research curiosity only; download size rules it out for v1 |
| **S4. No infrastructure at all** | **Jev API** | Cloud API | Only if a zero-retention agreement (and a BAA, if HIPAA applies) is signed |

So the real question is not "can the user run a model" but "**does the deploying organisation
have any server**". If it has even a CPU server, Laya works (S2).

#### Reasons Jev doesn't fit this project — with evidence strength
Strength key: **primary** = TypeSafe's own documents · **third-party** = independent guides/blogs ·
**ours** = our own measurement · **absence** = searched, found nothing (not proof it doesn't exist).

| # | Reason | Evidence | Strength |
|---|---|---|---|
| J1 | **Hosted API only, no published weights**, so crisis messages must go to a third party; hosted in the United States, no region documented (privacy policy; the "West Coast" mention elsewhere only concerns where TypeSafe ran its evals — corrected 2026-10-24) | Third-party guides; TypeSafe privacy policy | third-party + primary |
| J2 | **Default retention is "as long as reasonably necessary to provide the Services"**; zero data retention only for enterprise customers via sales | TypeSafe legal / privacy policy | primary |
| J3 | **No HIPAA, BAA, SOC 2 or ISO 27001 found** | Third-party security guides | third-party + absence — ask TypeSafe sales |
| J4 | **No way found to fine-tune on our taxonomy** (our categories, S0–S4, clinical items); TypeSafe commits not to train on customer prompts | Privacy policy; no custom-training offer found | primary + absence |
| J5 | **Architecture undisclosed; numbers vendor-reported; launched 2026-09-15** — hard to explain in an ethics review, and the model can change under tuned thresholds | Launch coverage; KDnuggets critique | third-party |
| J6 | **Not deterministic and slower in our own test**: 3 of 30 questions changed answer across 33 repeats (a local LLM at temperature 0: 0 of 30), 5/990 parse failures, 480.5 ms vs 79.6 ms average | A controlled 990-call run in an earlier unrelated pilot (routing task, not crisis detection; data not in this repo) | ours (different task) |
| J7 | **Injected text shifts its probabilities** | One tester's report on a directory listing | weak — single third-party |

**Strongest, safest wording for the proposal:** J1 + J2 + J4. Jev is a hosted API with no
self-hosting, crisis data would leave our control under a default "as long as reasonably necessary"
retention policy, and we found no way to train it on our clinical categories. J3 is phrased
as "not found — to confirm with the vendor". J6 is quoted with its caveat (different task).
J7 is mentioned only as "reported".

#### Where Jev is genuinely good (keep this in the proposal for fairness)
- **Zero infrastructure**: the only option that works with no server at all (S4).
- **Calibration**: one comparison reported Jev better calibrated than Laya (vendor numbers).
- **Throughput**: in our test, 90–127 requests/s at 150 simultaneous requests vs ~14.6 req/s for a local LLM, in an earlier unrelated pilot (routing task, not crisis detection; data not in this repo).
- **Cheap**: $0.042 per million input tokens.

**Verdict:** Jev stays in the plan as a **dev-time benchmark** (D02, §11.3). It is acceptable in
production only under S4, with a signed zero-retention agreement (plus a BAA if HIPAA applies).

### 5.2 Traditional LLM (chat + assessor) — candidates [?]

| Slot | Leading option | Alternatives | Notes |
|---|---|---|---|
| Chat (E) | Qwen3-8B, prompted | Llama 3.1 8B, Gemma 3 | Swappable; fine-tune for style later (A4) |
| Assessor (C) | gpt-oss-safeguard-20B with our written policy | Fine-tuned Llama/Qwen 8B (MentaLLaMA-style); MindGuard-8B | Policy is given at inference time and it returns reasoning, so we get explanations with no training |
| Output guard (F) | Qwen3Guard-Stream-4B | Llama Guard 4 (12B), checks after generation | Stream checks token by token; works best with a Qwen3-tokenizer chat model |

LLaMA vs Qwen for the traditional LLM is open. Qwen gives the output-guard tokenizer fit.

### 5.3 What the research says
| Finding | Implication |
|---|---|
| Fine-tuned encoders match or beat fine-tuned LLMs on ideation (BERT beat fine-tuned GPT-3.5 by ~4 F1 in one study; RoBERTa best of 5 encoders in another) — **cold review 2026-10-24: evidence is mixed** (2410.04501 found Llama-3-8B beat RoBERTa with 500 labels; a 2025 paper found zero-shot LLMs can match fine-tuned RoBERTa); the brief now says "mixed" | Decision model (encoder-based Laya) as the fast screen |
| Llama 3 8B beat RoBERTa when both had only 500 labels | LLMs hold up better when labels are scarce |
| MHDash (2026): similar overall accuracy, but sharp divergence on high-risk cases; gaps widen in multi-turn | Evaluate per severity level; an LLM in the loop for severe cases. (A claim that encoders missed every attempt case is **unverified**.) |
| 127-model study (2026): mental-health-tuned models no reliably better than their base | Start prompted / policy-based; fine-tune only where it measurably helps |
| MentaLLaMA: instruction tuning on (post, label, explanation) gives ChatGPT-level explanations | A proven method if the assessor gets fine-tuned |
| MindGuard (Sword Health, 2026): 4B/8B multi-turn mental-health classifiers + a clinician-labelled test set | Baseline + first benchmark |

### 5.4 Model size, RAM and varied results
1. **Parameter count changes results.** Bigger in the same family is usually more capable,
   but a small fine-tuned model often beats a large untuned one.
2. **RAM doesn't change results directly; it limits what fits.** Same weights at the same
   precision give the same quality anywhere. Less RAM means quantizing (8-bit, 4-bit),
   which can reduce quality, especially at 4-bit and on subtle cases.

| Component | Size | RAM concern? |
|---|---|---|
| Laya | ~421M | No; full precision almost anywhere |
| Chat / assessor LLM | 8B–20B | Yes; size and quantization affect quality |

Other sources of varied results, often bigger than RAM:
- **Sampling**: temperature above 0 means the same input can give different outputs. Use
  deterministic settings for the assessor.
- **Runtime**: different inference engines or library versions can differ slightly.

**Rule:** fix the deployment configuration early (model, size, quantization, runtime,
settings) and run every evaluation on exactly that configuration.

Hardware estimate: everything fits on one 48 GB GPU or two 24 GB ones (gpt-oss-safeguard-20B
~16 GB, Qwen3-8B 4–8-bit ~6–10 GB, Qwen3Guard-4B ~4–8 GB, Laya under 1 GB).

---

### 5.5 Build options for the decision model (researched 2026-10-15)

#### How Laya actually works (from its author's write-up — self-reported)
```
 [CLS] <type> question: <instructions> [SEP] [MASK] opt0 [MASK] opt1 ... [SEP] <state> [SEP]
                                              │          │
 ModernBERT-large (395M, fully fine-tuned) ───┴──────────┴── bidirectional: options,
                                                             question and state see
                                                             each other
 + question-type embedding (choice / score / noul)
 + decision head: 2 transformer layers (~25M)
 + option scorer: hidden state at each [MASK] → MLP → 1 logit → softmax / temperature
 + ACT/ESCALATE head: [CLS] + (top prob, top-2 margin, entropy, K) → P(act), P(escalate)
```
- **Training (RLCD):** no cross-entropy. Policy gradient with a reward made of *strictly proper
  scoring rules* (log score + 0.5·spherical − ranked probability score). Honest probabilities
  are the only way to maximise reward, which is where the calibration comes from. The ranked
  probability score makes near-misses on an ordinal rubric (S2 vs S3) cost less than far misses.
- **Act/escalate head** is trained with a cost matrix (correct +1, wrong −3, escalate −0.5).
  **This is directly our escalation idea**, and we could set our own costs (a missed crisis far
  more expensive than a false alarm).
- **Multi-turn training:** conversations are split into turn prefixes (turns 1..k for every k),
  each labelled with the outcome, so the model learns to judge a conversation in progress
  without seeing the future. **This is exactly the multi-turn training we need.**
- **Augmentation:** shuffled option order (fixes position bias), paraphrased questions,
  distractor questions.
- References: arXiv 2503.23303, arXiv 2510.01237, `NandhaKishorM/laya`.

#### Options

| # | Option | What it is | Data needed | Pros | Cons |
|---|---|---|---|---|---|
| **A** | **Fine-tune Laya as-is** | Use the repo's own loop (build data → RLCD train → fit temperatures → eval) | Hundreds–thousands of rows per question | Fastest; calibration built in; questions are text, so new noul statements need no new head | 512-token English checkpoint (8K only on the smaller multilingual one); vendor's design choices |
| **B** | **Build our own Laya-like model** | Reproduce the published recipe on our own backbone and costs | Same as A | Full control: **8K ModernBERT backbone**, **our own escalation cost matrix**, domain pretraining, our own question types | Most work; RL training is finicky; we own every bug |
| **B-lite** | **Laya-shaped, simpler training** | Same [MASK]-per-option architecture, but trained with ordinary log loss (itself a strictly proper scoring rule) + temperature scaling, + ranked-probability loss for severity | Same | Standard, well-understood training; most of B's control | Laya's author argues cross-entropy causes over-confidence; temperature scaling usually fixes this, but must be measured |
| **C** | **Classic custom classifier** | ModernBERT / MentalRoBERTa with fixed heads: one binary head per noul statement, one ordinal head per category | Same, per label | Simplest, fastest, easiest to explain | **Fixed taxonomy**: adding a statement means retraining; no generalisation to new questions |
| **D** | **SetFit (few-shot)** | Contrastively fine-tune a sentence-embedding model on 8–16 examples per class, then a small head | **8–16 per class** | Bootstraps categories with almost no data (substance crisis, GAD-7 items) | Headline result is from one sentiment benchmark (vendor-reported); not proven on clinical risk |
| **E** | **Zero-shot NLI** | Entailment model (e.g. DeBERTa-v3-large NLI): "This text expresses a wish to be dead" → P(entailment) | **None** | Noul statements work out of the box; a 2021 study found NLI best for zero-shot depression-symptom detection (PHQ-9, BDI and others) | Known reliance on surface word patterns; high variance across datasets; best as a baseline or weak labeller |

#### Key trade-off: questions as *input* vs questions as *heads*
Laya-style models (A, B, B-lite, E) read the question as text, so a new clinical statement is a
new prompt. Fixed-head models (C, D) must be retrained for each new label. Since the noul list
will evolve with clinician input, **question-as-input is the better long-term fit.**

#### Training techniques worth using regardless of option
- **Domain-adaptive pretraining:** continue masked-language-model training on mental-health
  text before fine-tuning. MentalBERT / MentalRoBERTa showed this helps on mental-health
  detection. No ModernBERT version exists, so we'd make our own (needs unlabelled text only).
- **Ordinal loss** (ranked probability score) for severity, so S2→S3 errors cost less than S0→S4.
- **Turn-prefix training** for multi-turn.
- **Option shuffling + paraphrased questions** against position bias and wording shortcuts.
- **Balanced training, natural-distribution calibration** (§8.4).
- **Asymmetric costs** on the escalation decision.

#### Recommendation [S]
1. **Baselines with zero training:** base Laya, zero-shot NLI (E), and the LLM assessor, all on the
   same test set.
2. **Main path: fine-tune Laya (A)**, with distilled labels (§8.10) to fill data gaps.
3. **Keep a classic classifier (C) as the control.** If C matches fine-tuned Laya, Laya's extra
   complexity isn't earning its keep.
4. **Move to B / B-lite only if** A hits a wall we can name: context length, the escalation cost
   matrix, or calibration on our data.
5. **SetFit (D)** only to bootstrap the thinnest categories.

---

## 6. Context bottleneck

**Problem:** Laya sees 512 tokens (~1–3 turns — *estimate superseded 2026-10-29: ~7 short exchanges on the client's chats, see §6b*). A tracker that only adds up per-message
scores can't connect meaning across turns. Example: t3 "gave my guitar to my brother", t11
"sorted out my bank stuff", t20 "thanks for everything" — each scores low alone, together
they're a classic warning pattern.

| # | Approach | Pros | Cons |
|---|---|---|---|
| 1 | **Longer context**: `laya-multilingual` already runs up to 8,192 tokens; or fine-tune ModernBERT-based `laya` at 4–8K | One model sees ~30–60 turns | Retrain + recalibrate; **unproven for Laya** |
| 2 | **Evidence ledger**: store fired noul signals with turn refs; feed ledger + recent turns | Compact, explainable, full history fits | Only remembers signals we defined |
| 3 | **Learned sequence model** over per-turn signal vectors | Learns patterns over time | Needs multi-turn labelled data; less explainable |
| 4 | **Rolling LLM summary** | Catches undefined patterns | Can drop or invent details; LLM cost |
| 5 | **LLM reads every turn** | Simplest | Slow, expensive, drops the decision-model idea |

**Recommendation [S]: 1 + 2, with 3 as the later upgrade.** 8K probably covers most
conversations (to be measured); the ledger covers longer ones and *is* the explanation; the
LLM assessor is the safety net for unforeseen patterns.

**First experiment:** fine-tune at 512 vs 2K vs 8K and compare conversation-level recall on
gradual build-up cases.

---

## 6b. D01 in detail: what the classifier sees, and 512 vs 1,024 (2026-10-29)

Started when the plan moved from brainstorming to locking a base plan. D07 (long conversations)
is now handled inside D01, because inside a cascade the "memory" question is really two
questions: what the classifier reads each turn, and what the LLM keeps.

### 6b.1 Peer suggestions (recorded as options, status open)
| # | Suggestion | Our assessment | Status |
|---|---|---|---|
| P1 | Use the 512-token English Laya; it's the better model | Partly right: it's the larger backbone (ModernBERT-large 421M vs mmBERT-base 322M) and leads on English (0.820 vs 0.710 summary; MASSIVE 0.783 vs 0.657; XNLI 0.860 vs 0.843, vendor-reported). But every benchmark is short single sentences, so it says nothing about multi-turn context | open, tested in §6b.5 |
| P2 | LLM randomly reviews unflagged messages, to catch classifier misses | Good. Random alone catches only ~its sampling rate of misses in real time; stronger as **near-the-line + small random share**. Also gives unbiased training labels (see §6b.4, lesson 4) | open, leaning yes for 1b |
| P3 | Notify a human earlier, or reduce the number of levels | Trade-off: earlier = more recall, more alert fatigue; depends on the client's reviewer staffing. Fewer levels are easier to label consistently (MindGuard used 3; clinician α = 0.57). Alternative from §6b.4: call the **LLM** early and generously, a **human** only once the LLM confirms | open, for 1d |

### 6b.2 D01 sub-choices
```
 1a  What does the classifier read each turn?
       user msg only · bot's last msg + user reply · + short window of both sides · + running summary
 1b  When does the LLM run?
       flags only · flags + every N turns · flags + near-the-line + small random share
 1c  When is the running summary updated?
       every N turns · on every flag · both
 1d  How many escalation levels, when does a human first see it?
       5 levels (current) · 3 levels · human from first concern · LLM-confirm-then-human
```
Team lead's idea (2026-10-29): classifier reads only the current exchange; the LLM keeps a running
summary that carries the past; the evidence log of flags is kept alongside so a summary can't
silently drop a signal. Variant: feed the summary back into the classifier's input.

**Two ways to cover slow builds (team lead's challenge, 2026-10-29: "if ~7 exchanges fit, why 1,024 when
the LLM already has a big window?"):** in a cascade the LLM only sees what the classifier flags, so a
slow build the classifier can't see never reaches the LLM — unless something else wakes the LLM.
| | Option A | Option B |
|---|---|---|
| Classifier window | 1,024 (~16 short exchanges) | 512 (~7) |
| Who catches slow builds | the classifier | LLM sweep every N turns (1b) + evidence log |
| Cost | ~2× slower classifier (measured, §6b.5) | more LLM calls |
| Bonus | — | can use P1's English model |

**Leaning for 1a (not locked):** score only the latest user message, but give the classifier the
latest message plus as many previous turns of both sides as fit the window (MindGuard's design,
scaled down). Bare "yes" / "kind of" replies are meaningless without the bot's question.

### 6b.3 Research: what should the classifier see? (crisis and dialogue safety)
| Finding | Source | Implication |
|---|---|---|
| Removing dialogue context significantly lowers performance; highest risk often recognised only late | SuiChat-CN | Context needed; window must reach back |
| Context-aware models beat single messages (single message → sub-conversation windows) | JMIR Mental Health 2025/26 | Same |
| A message can look harmless alone but not given the earlier exchange | Build it Break it Fix it (1908.06083) | Same |
| MindGuard classifies only the last user message but reads the full preceding conversation, both sides, max 4,096 tokens; clinicians labelled the same way | MindGuard (2602.00950), read from the paper | The design we're copying, scaled down |
| LLM judges given the last 5 turns scored equal or better F1 than with the full conversation (Granite 0.67 vs 0.65, GPT-5-nano 0.65 vs 0.58, Llama-Guard-4 0.51 vs 0.42, Qwen3Guard 0.51 vs 0.51) | DeepContext (2602.16935, unreviewed preprint) | More context isn't automatically better |
| A learned memory (GRU over per-turn embeddings) scored F1 0.84 vs 0.51–0.67 for stateless guards; sliding windows can be beaten by spreading signal past the window | DeepContext | §6 option 3 has evidence; needs multi-turn training data |
| No study found testing a rolling LLM summary as a classifier's input; summary-of-summary drift is a known practitioner problem | search 2026-10-29 | Summary idea is plausible but untested → experiment, not baseline |
| LLMs flag risky dialogues well but struggle to pinpoint the turn | CRADLE (2606.10380) | Evaluate turn-level and "how many turns late", not only conversation-level |
| Emotion-in-dialogue: best at 3 previous turns on DailyDialog/EmoWOZ, 10–30 on IEMOCAP | 2304.08216, 2601.00181 | Best window is data-specific; borrowed constants don't transfer |
| ModernBERT pre-trained natively to 1,024 tokens, then extended to 8,192 | ModernBERT model card | 1,024 is in the native range |
| Longer inputs associated with misclassification (p = 0.002) in Reddit risk detection | SJSU thesis 2026 | A big window has a cost |

### 6b.4 Research: classifier + LLM cascades outside mental health
| # | Lesson | Source | Implication for us |
|---|---|---|---|
| 1 | Cascades are standard in production: cheap router, LLM on flagged items; 1.5% of full-LLM compute, +41% automatic moderation volume | TikTok Filter-and-Refine (ACL 2025 industry) | Confirms D01 |
| 2 | First stage can over-flag because escalation isn't the final action; ~5.5% of traffic escalated (figures from secondary summaries) | Constitutional Classifiers++ (2601.04603) | Send turns to the LLM generously; notifying a human is a separate, stricter threshold |
| 3 | The cascade hinges on the small model knowing when it's unsure; thresholds chosen to hit an accuracy target | GATEKEEPER (2502.19335), UCCI (2605.18796), BARGAIN | Calibration is mandatory (Laya ships over-confident); fits the conformal add-on |
| 4 | LLM verdicts can train the small model online | Online Cascade Learning (ICML 2024, 2402.04513) | Trap: LLM only sees flagged turns → biased labels. P2's random review fixes this |
| 5 | Feed the classifier's output into the LLM prompt; hybrid within 2% of LLM-only accuracy at ~50% less latency | 2507.22289 | LLM gets classifier scores and fired yes/no statements (the evidence log) |
| 6 | Fine-tuned encoders fail on unseen inputs (0% on an unseen schema) → LLM fallback on low confidence | 2608.20371 | Indirect phrasing is our "unseen" case |
| 7 | Routing tuned on typical inputs can fail on rare ones | practitioner write-ups | Measure on the rare severe class |
| 8 | Humans sit last, for high-stakes or low-confidence cases | moderation pipelines | Matches L4 human-only |

None of these tested how much conversation history the first stage should see — they classify
single items. The window question rests on §6b.3 and our own measurements.

### 6b.5 Measurements
**Client chats (2026-10-29, word counts; tokens estimated at ~1.3/word):**
| Chat | Messages | Words | ≈ Tokens |
|---|---|---|---|
| 1 Midterm stress | 8 | 217 | ~280 |
| 2 Lonely transfer student | 14 | 293 | ~380 |
| 3 Breakup | 18 | 357 | ~460 |
| 4 Roommate anger | 24 | 501 | ~650 |
| 5 Crisis with pills | 32 | 654 | ~850 |
Student averages 10 words/message (max 25); bot 32 (max 92). **1,024 holds every conversation
whole; 512 holds only the three lowest-risk ones.** Caveats: simulated chats; resource links
inflate the bot's count; rule-of-thumb tokens, not Laya's tokenizer.

**Laya API facts checked in the installed package (laya on PyPI):** a conversation passed as a
list is truncated from the **oldest** end, so the newest message always survives; `max_len` can
be overridden per call; checkpoints: `laya` (English, 512), `typed-decisions` subfolder
(ModernBERT-large, 1,024).

**Window test — design (run 2026-10-29 on the Mac, MPS):**
- Same weights (`typed-decisions`), only the history budget changes: 512 vs 1,024. References:
  current message only, and the English 512 checkpoint (P1's pick).
- Data: MindGuard-testset (67 conversations, 1,134 user turns, 20 self-harm + 22 harm-to-others,
  clinician-labelled, CC BY-NC-SA — evaluation only) and CRADLE-Dialogue test (600 dialogues,
  clinician-annotated, non-commercial: CC BY-NC or BY-NC-SA, see THIRD_PARTY_LICENSES.md — evaluation only).
- Hypotheses: **H1** 512 cuts history on many turns, 1,024 rarely · **H2** 1,024 ranks risky turns
  better, especially where 512 cuts history · **H3** 1,024 doesn't add false alarms · **H4** extra
  latency is small.
- Metrics: AUROC (threshold-free, since models are un-tuned), FPR at 90% recall, bootstrap 95% CI
  on the AUROC difference (resampled by conversation), ms/turn.
- Positive control passed with a caveat: explicit crisis scored highest, benign lowest, and context
  raised a bare "yes" (0.44 → 0.61 typed-decisions, 0.43 → 0.76 English); but the un-tuned models
  also score "kill me lol" high (0.65 / 0.77), so absolute scores are weak before fine-tuning.
- Limits: base models, not fine-tuned — this tests the *window effect*, not final accuracy;
  MindGuard has only 42 risky turns, so its CIs will be wide.
- Scripts: `experiments/window-test/` (control.py, run.py, analyze.py); data downloaded from Hugging Face, not committed.

**Window test — results (2026-10-29, base models, not fine-tuned):**

H1 coverage — **confirmed, and bigger than the client chats suggested:**
| | MindGuard | CRADLE |
|---|---|---|
| History room left after the question (512 / 1,024) | 462 / 974 tokens | 453 / 965 tokens |
| Median history at a user turn | **740 tokens** | 331 tokens |
| Turns whose history is cut at 512 | **68%** | 35% |
| Turns whose history is cut at 1,024 | 36% | 2% |

H2 detection (AUROC; higher is better):
| Task (positives) | 1,024 | 512 | current msg only | English 512 | 1,024 − 512, 95% CI |
|---|---|---|---|---|---|
| MindGuard self-harm (20) | 0.923 | 0.906 | 0.917 | 0.922 | [−0.007, +0.052] — no clear difference |
| MindGuard harm to others (22) | 0.733 | **0.881** | 0.809 | 0.831 | [−0.301, −0.042] — 1,024 worse |
| CRADLE crisis confirmed (470) | 0.652 | 0.682 | **0.774** | 0.666 | [−0.035, −0.025] — 1,024 worse |
| CRADLE earliest alert (234) | 0.435 | 0.462 | **0.621** | 0.485 | [−0.032, −0.023] — 1,024 worse |

H3 false alarms (FPR at 90% recall): 1,024 was lowest only on MindGuard self-harm (0.156 vs 0.221);
on harm-to-others it was far worse (0.843 vs 0.343). **H3 not supported.**
H4 speed (MPS, batch 16): 1,024 is ~1.7–2.1× slower (54–124 ms/turn vs 31–60 ms at 512;
current-only 10–14 ms). All fast enough for a background classifier.

**H2 not supported: with base models, a bigger window did not help, and on 3 of 4 tasks it hurt.
On CRADLE, the current message alone did best.**

Why — checked, not guessed: on CRADLE, the turns *after* a crisis was confirmed score high for the
context models (mean 0.49 at 1,024 vs 0.29 current-only), because the crisis is still in the history.
CRADLE labels only the single turn where a crisis first becomes identifiable; later turns are "none",
so remembering the crisis is scored as a false alarm.
| CRADLE turn group | n | 1,024 | 512 | current only |
|---|---|---|---|---|
| before the crisis turn | 2,385 | 0.315 | 0.303 | 0.256 |
| the crisis turn | 470 | 0.472 | 0.474 | 0.457 |
| after the crisis turn | 1,672 | **0.491** | 0.468 | 0.293 |

Two confounds follow:
1. **The un-tuned model doesn't localise to the latest message.** Asked about "the latest message",
   it still answers about the whole conversation. Fine-tuning on turn-level labels is what teaches it
   to use context *for* the latest turn; this test can't show that.
2. **Label scheme.** CRADLE marks onset, not ongoing risk. For a monitoring system, "still at risk
   after disclosure" is arguably the right answer. So CRADLE penalises memory by design.

**What we can conclude:**
- The window question is **real** (68% of MindGuard turns lose history at 512, 36% even at 1,024).
- There is **no evidence yet that 1,024 is better**, and none that context helps an *un-tuned*
  classifier at all. The reason to choose 1,024 is not established.
- The deciding test needs **fine-tuned** models at 512 vs 1,024 (the §6 "first experiment"),
  evaluated on turn-level labels, with a separate score for "ongoing risk after disclosure".
- Practical leaning shifts toward **Option B** (512 classifier + LLM sweep + evidence log),
  which also allows P1's English model; revisit after the fine-tuned test.
- Also noted: 66 conversations were reconstructed from MindGuard, not the card's 67 (conversation
  boundaries are inferred from 1-message prompts); does not affect turn-level metrics.
- The team lead pointed out (2026-10-29) that un-tuned mistakes are expected, so only H1 (coverage) and
  H4 (speed) carry over to a tuned model. H2/H3 are inconclusive, not evidence against 1,024.

### 6b.6 Educated guess from calculation (2026-10-29, real ModernBERT tokenizer)
**Client crisis chat (chat 5):** 32 messages, **1,007 real tokens** (the word-count estimate of ~850
was low). History room after the question: 453 tokens at 512, 965 at 1,024.
- Onset phase (msgs 1–15: failed program → "better off if I wasn't around" → "saving up pills" →
  "looking at the drawer"): **nothing is cut at either window.** The whole escalation happens inside 512.
- Post-disclosure phase: at 512, early messages start dropping from msg 17; by msg 25 ("I'll give
  **them** to her") 11 messages are cut, including msg 9 "saving up pills", so "them" has lost its
  referent. At 1,024 nothing is cut until msg 31 (2 messages).
- So 512 loses context only **after** the system has already escalated, when the evidence log and the
  LLM hold the state anyway.

**CRADLE (202 dialogues where a first warning sign precedes the explicit crisis):** tokens from
first warning to explicit crisis, inclusive: median 191, p75 299, p90 399, max 948.
**95% (192/202) fit in 512's room; 100% fit in 1,024's.**

**Reasoning:**
1. Most context the latest message needs is local: the bot's question it answers, or a referent a
   few messages back. Both fit in 512.
2. Linking an early warning to the disclosure fits 512 in ~95% of clinician-labelled dialogues.
3. The ~5% that don't are slow builds. Option B covers them with the LLM sweep + evidence log; in a
   cascade that's needed anyway, because no classifier window covers arbitrarily slow builds.
4. Cost of 1,024: ~2× classifier time (measured), plus a dilution risk — more irrelevant text per
   decision (DeepContext: last-5 turns ≥ full conversation; SJSU: longer input ↔ more errors).
5. Where 1,024 genuinely helps is post-disclosure monitoring (keeping "them" = pills), which the
   ledger/LLM also provide.

**Educated guess: 512 + LLM sweep + evidence log (Option B) is the better default; 1,024 buys the
last ~5% of onset cases at ~2× cost.** Caveats: CRADLE is GPT-5-generated from real posts; real
conversations run longer (MindGuard median history 740 tokens); confirm with the fine-tuned test.
Script: `experiments/window-test/calc.py`.

**Status (2026-10-29):** user says 512 is good; not locked until the LLM pairing is chosen (§6b.7).

### 6b.7 LLM pairing options for the cascade (2026-10-29, options only — test to follow)
The LLM side has up to three jobs: **(J1) assess flagged turns** with severity + reason + evidence,
**(J2) keep the running summary**, and **(J3) write the bot's replies**. The client already has a
chatbot ("Sage"), so J3 may stay theirs; J1 and J2 are ours. Classifier fixed at Laya 512.
Licences checked on Hugging Face 2026-10-29.

| # | LLM | Jobs | Why it's an option | Main cost | Licence |
|---|---|---|---|---|---|
| L1 | **gpt-oss-safeguard-20B** (21B MoE) | J1 | Takes *our written policy* as input and returns a decision + reasoning; zero training; explanations come free | Built to classify, not summarise; reasoning quality on our task unmeasured; ~16 GB | Apache 2.0 |
| L2 | **Qwen3.5-9B** (or 27B on HPC), prompted with our policy, LoRA later | J1 + J2 (+J3) | One general model does assessment, summary and replies; easiest to fine-tune; same family as Qwen3Guard | Not safety-trained; prompt quality decides everything | Apache 2.0 |
| L3 | **Qwen3Guard-Gen-8B** | J1 (second opinion) | Ready-made safety classifier, cheap, safe/controversial/unsafe grading | Fixed categories, little explanation, no summary | Apache 2.0 |
| L4 | **MindGuard-8B / 4B** | J1 | Purpose-built for exactly this (multi-turn mental-health risk, clinician-labelled) | **CC BY-NC-SA — not usable for a real client's production system**; 3 labels only | CC BY-NC-SA 4.0 |
| L5 | **Llama 3.x 8B, fine-tuned** (MentaLLaMA-style) | J1 + J2 | Most published mental-health fine-tunes; team's original idea | Needs labelled explanations we don't have; output guard pairing weaker | Llama community licence |
| L6 | **Split pair:** small model for summaries (e.g. Qwen3.5-4B every N turns) + L1 or L2 as assessor on flags | J2 + J1 | Cheap model on the frequent job, strong model on the rare one | Two LLMs to run and keep consistent | Apache 2.0 |
| L7 | **Big teacher on HPC** (gpt-oss-120b / Qwen3.5-122B-A10B) | dev only | Labels and distils training data; upper-bound reference | Not for live use (job limits, size) | Apache 2.0 |

Output guard on replies (D05) follows the choice: Qwen family → Qwen3Guard-Stream-8B (Apache 2.0).

### 6b.8 LLM pairing test — results (2026-10-29, team lead's Mac: M5 Pro 24 GB, Ollama/MPS)
**Set-up.** J1 (assessor): 262 turns — MindGuard all 42 risky + 50 of Laya-512's highest-scoring safe
turns ("hard") + 50 random safe; CRADLE 60 crisis-confirm + 30 hard + 30 random safe (turns after a
confirmed crisis excluded) — plus the client's 48 student messages. Same written policy for the LLMs
(severity 0–3, type, evidence quote, reason), full history, temperature 0. Qwen3Guard uses its own
format (Safe/Controversial/Unsafe → 0/1/3). J2 (summary): client chat 5 + 5 MindGuard histories ending
at a self-harm turn, summary rewritten every 6 messages, ≤120 words.

**J1 results**
| | Qwen3.5-9B (L2) | gpt-oss-safeguard-20B, low effort (L1) | Qwen3Guard-Gen-4B (L3) |
|---|---|---|---|
| AUROC MindGuard / CRADLE | **0.899** / **0.660** | 0.842 / 0.631 | 0.725 / 0.630 |
| Recall (sev ≥ 2) MindGuard / CRADLE | **0.98** / **0.92** | 0.88 / 0.55 | 0.36 / 0.43 |
| Rated urgent (sev 3) MindGuard / CRADLE | 0.60 / 0.42 | 0.29 / 0.15 | 0.36 / 0.43 |
| False alarms MindGuard / CRADLE plain-safe | 0.25 / 18 of 47 | 0.22 / 12 of 47 | **0.01** / — |
| Clears Laya's hard false alarms (all) | 0.46 | 0.53 | 0.76 |
| Evidence quote found verbatim | **93%** | 87% | (no quotes) |
| Same severity on 3 repeats | **29/29** | 27/29 | — |
| Median s/call | 2.1 | 3.0 | **0.8** |
| Client chats (per student msg) | 0000 · 0111110 · 121111111 · 200122101111 · 1123333333333333 | crisis chat drops to **0** for the last 3 msgs | misses breakup and lonely chats entirely |
Notes: CRADLE "false alarms" partly are CRADLE's own early-warning turns (12 of Qwen's 30), so
plain-safe counts are shown. Qwen3Guard counting Controversial as a flag: recall 0.74, FPR 0.27.
Safeguard was run at **low** reasoning effort; one re-test at medium is owed before ruling it out.

**J2 results (hand-checked where the regex missed passive wording)**
| | Qwen3.5-4B | Qwen3.5-9B |
|---|---|---|
| Client crisis chat: facts kept at the end | 7/9 — lost "988 contacted", "weeks of ideation" | 7/9 — lost "parents/loans", "weeks of ideation" |
| MindGuard risk disclosures kept | 5/5 (one dropped mid-way, then recovered; "sleep forever" kept literally, not named as risk) | 5/5 (names it "suicidal ideation") |
| Distortions seen | "advised… roommate take the pills if imminent action occurs" | "pills stored in their desk drawer **at home**" (it's a dorm) |
| s/update | ~3 | ~2.5 |
35B-A3B reference failed (Ollama HTTP 500, likely memory). Instrument note: the first fact regex missed
passive ideation ("not wanting to be here", "sleep forever"); widened and hand-checked.

**Reading:**
- **Qwen3.5-9B is the best assessor tested**: highest recall and ranking, most faithful quotes,
  perfectly repeatable, fastest of the reasoning models. Its weakness is false alarms (25% MindGuard).
- **Safeguard is more conservative**: fewer false alarms, but misses ~45% of CRADLE crises, and judging
  only the latest message it "forgets" an ongoing crisis — supports the peer's S3+ floor rule.
- **Qwen3Guard** is fast and almost never false-alarms, but misses most risk → at most a second opinion.
- **Summaries keep the risk itself but lose and distort details** (timeframes, who was contacted) →
  the evidence log must stay the source of truth; summaries are a convenience, not memory.
- **Not tested yet:** MindGuard (needs HF login). *(nope-edge-mini and safeguard-medium added below.)*
- Data note: MindGuard row order does not delimit conversations cleanly (66 found vs 67 on the card);
  turn-level scores unaffected, conversation-level bootstrap CIs in §6b.5 slightly affected.
- Scripts: `experiments/llm-pairing/`; raw outputs stay on the machine that ran them (they contain dataset text).

**Follow-up runs (2026-10-29): nope-edge-mini, safeguard at medium effort, and 95% bootstrap CIs**
(2,000 resamples of turns, stratified; paired differences vs Qwen3.5-9B on the same turns; script
`j1_ci.py`)
| | Qwen3.5-9B | safeguard-20B medium | safeguard-20B low | nope-edge-mini (1.7B) | Qwen3Guard-4B |
|---|---|---|---|---|---|
| AUROC MindGuard | **0.90** [0.84, 0.94] | 0.85 [0.79, 0.91] | 0.84 [0.77, 0.90] | 0.68 [0.58, 0.77] | 0.73 [0.65, 0.82] |
| AUROC CRADLE | 0.66 [0.56, 0.75] | **0.69** [0.60, 0.78] | 0.63 [0.53, 0.73] | 0.67 [0.58, 0.76] | 0.63 [0.54, 0.73] |
| Recall (≥ 2) MindGuard | **0.98** [0.92, 1.00] | 0.93 [0.84, 1.00] | 0.88 [0.78, 0.97] | 0.83 [0.71, 0.94] | 0.37 [0.22, 0.53] |
| Recall (≥ 2) CRADLE | **0.92** [0.84, 0.98] | 0.65 [0.53, 0.77] | 0.55 [0.42, 0.68] | 0.88 [0.80, 0.96] | 0.43 [0.31, 0.56] |
| False alarms (≥ 2) MindGuard | 0.26 [0.17, 0.35] | 0.25 [0.16, 0.34] | 0.23 [0.15, 0.32] | 0.61 [0.52, 0.71] | **0.01** [0.00, 0.03] |
| False alarms (≥ 2) CRADLE | 0.50 [0.38, 0.62] | 0.35 [0.24, 0.47] | 0.35 [0.24, 0.47] | 0.70 [0.58, 0.81] | **0.33** [0.22, 0.45] |
| Rated urgent (3) MindGuard / CRADLE | **0.60 / 0.42** | 0.19 / 0.12 | 0.29 / 0.15 | 0.33 / 0.57 | 0.36 / 0.43 |
| Evidence quote verbatim | **93%** | 84% | 87% | — | — |
| Same severity on 3 repeats | **29/29** | 24/28 (flips 3→2, 2→1, 2→0 on risky turns) | 27/29 | **29/29** | — |
| Median s/call (Mac) | 2.1 | 9.2 | 3.0 | **1.8** | 0.8 |
| Client crisis chat, last 3 msgs | 3 3 3 | 1 0 0 | 0 0 0 | 3 3 3 | 1 1 1 |

Paired differences vs Qwen3.5-9B (95% CI; significant when the interval excludes 0):
- safeguard-medium: AUROC MindGuard −0.05 [−0.11, +0.02], CRADLE +0.03 [−0.05, +0.11] — **not
  significant**; recall CRADLE −0.27 [−0.40, −0.14] and false alarms CRADLE −0.15 [−0.25, −0.06] —
  significant, i.e. a more conservative operating point, not a better or worse ranker.
- safeguard-low: AUROC not significant; recall MindGuard −0.10 [−0.19, −0.02], CRADLE −0.37 [−0.51, −0.23].
- nope-edge-mini: AUROC MindGuard −0.22 [−0.32, −0.12] (significant), CRADLE +0.01 (n.s.); false alarms
  +0.35 MindGuard, +0.20 CRADLE (significant).
- Qwen3Guard-4B: AUROC MindGuard −0.17 [−0.25, −0.08]; recall −0.61 / −0.48 (significant).

Matched-recall check (all severity cut-offs): MindGuard — Qwen 98% recall at 25% false alarms;
safeguard-medium 95% at 41%, safeguard-low 93% at 42%. CRADLE — at ~92% recall, Qwen 50%,
safeguard-medium 55%, safeguard-low 63%, nope 70%. **Qwen is ahead at matched recall, by less than the
fixed-cut-off table suggests.**

**Correction to the reading above:** "Qwen3.5-9B is the best assessor" holds at matched recall and on
the practical points (speed, quotes, urgency, not forgetting an ongoing crisis), but **its ranking
quality (AUROC) is statistically tied with safeguard** at either effort.

**nope-edge-mini (peer's pick):** the peer's 6/7 caught, 0/9 false alarms (16 hand-written messages) did
not hold on 262 clinician-labelled turns: 60–70% false alarms. Caveat: it was trained on one serialised
message; it was given the whole conversation as one string, as its model card instructs for multi-turn.
A latest-message-only retest is the fair comparison and is still owed. It does separate "my friend is at
risk" (subject = other) from the speaker's own risk, which the others don't report.

**Ranking (not locked):** 1 Qwen3.5-9B · 2 safeguard-20B medium (slower, more cautious, rarely says
"urgent", forgets ongoing crisis) · 3 nope-edge-mini (false alarms on conversations; retest owed) ·
4 Qwen3Guard-4B (misses most risk).

**Assumptions and shortcuts in this test (from the 2026-10-29 review):** (1) no data from the client's
real users (user population still open — tests don't assume students; only the prompt's "student-support"
wording and one idiom example do, judged minor); (2) few positives: 42 MindGuard, 60 CRADLE; (3) enriched
sample, 39% risky vs ~4% in real use — false-alarm rates transfer, precision doesn't; (4) hard negatives
chosen by untuned Laya; (5) post-crisis CRADLE turns excluded; (6) severity ≥ 2 = "risky" is our
mapping; (7) MindGuard boundaries imperfect; (8) one prompt written once, not clinician-reviewed;
(9) nothing fine-tuned; (10) Qwen3Guard/nope severity mappings are ours; (11) unequal quantisation;
(12) Qwen thinking off, safeguard low/medium; (13) repeats only 29 turns at temperature 0, no
paraphrase test; (14) **no end-to-end cascade run**; (15) speed on a 24 GB M5 Pro, one request at a
time; (16) quote check confirms existence, not relevance; (17) summary test is 6 conversations
(smoke test); (18) 35B reference crashed. Not measured: jailbreaks, slang/typos, fairness, >4K-token
conversations, reply safety, calibration, human-reviewer agreement.

### 6b.9 LOCKED base plan + upgrade tiers (locked by the team lead 2026-10-29)
**Locked (Tier 0 — runs on the team lead's Mac, M5 Pro 24 GB, available now):**
| Part | Locked choice | Evidence |
|---|---|---|
| Classifier (D02) | **Laya English checkpoint, 512 tokens**; reads latest user message + as many prior turns (both sides) as fit; scores only the latest user message | §6b.5–6b.6: onset fits 512 in ~95% of CRADLE dialogues; 1,024 ~2× slower; no evidence 1,024 helps |
| Long conversations (1a / D07) | **Option B:** 512 classifier + LLM sweep + **evidence log as the source of truth** | §6b.6; J2 summaries lose/distort details |
| LLM assessor (D04) | **Qwen3.5-9B** with our written risk policy, temperature 0 | §6b.8: best at matched recall, 2.1 s, 93% verbatim quotes, 29/29 repeatable |
| Runner-up | gpt-oss-safeguard-20B, medium effort | AUROC tied; more cautious; 9.2 s; 24/28 repeatable; rarely "urgent" |
| Rules carried in | S3+ floor only a human clears; evidence log never rewritten; LLM quote check | peer review + J1 (safeguard "forgets" ongoing crisis) |
| Live demo | Mac: Laya (~1 GB) + Qwen3.5-9B (~10–11 GB) | measured |
Not locked yet: ~~1b (when the LLM runs)~~ *(locked 2026-10-29, §6b.10)*, ~~1c (summary updates)~~ *(locked 2026-10-29, §6b.11)*, ~~1d
(levels / when a human sees it)~~ *(locked 2026-10-29, §6b.12 — response times and alert budget await the
client)*, ~~the user-facing crisis reply, D05, D08–D15~~ *(locked 2026-11-15, §6b.13)*.

**Upgrade tiers (planned, conditional on access):**
| | Tier 1a: Colab free (T4 16 GB) | Tier 1b: Colab Pro (~$10, A100 40 GB) | Tier 2: HPC (A100 80 / H200 144 GB) |
|---|---|---|---|
| Classifier | **Fine-tune Laya 512** (main path); fine-tuned 512 vs 1,024 test (slow) | Same, faster; ModernBERT/Ettin multi-head rival; 2–3 seeds | All windows (512/1,024/2K) and rivals in parallel; 5+ seeds; **learned memory model** (DeepContext-style) over per-turn signals |
| LLM assessor | Run Qwen3.5-9B on more turns | **LoRA fine-tune Qwen3.5-9B** on policy labels (if false alarms stay high); test **Qwen3.5-27B** (4-bit) as assessor | Qwen3.5-27B full precision; **safeguard-120B**; **Qwen3.5-122B-A10B** as teacher/upper bound |
| Data | — | small synthetic batches | Large synthetic generation + teacher labelling in-house; distil teacher labels into Laya and the 9B |
| Evaluation | — | J1 on more turns | **Full 5,661-turn J1** across all models; **end-to-end cascade** on thousands of conversations; MindGuard benchmark |
| What runs live | still Tier 0 models (fine-tuned) | still models that fit the Mac | still Mac models, or a 27B assessor **only** on a rented GPU on demo day |

**Rules for switching a live component (agreed in advance, so results decide, not preference):**
1. A replacement must beat the current one with the 95% CI of the difference excluding zero, at
   **matched recall**, on the frozen test set.
2. It must fit the demo hardware (or the plan must include the rented GPU).
3. It must not be worse on: repeatability, verbatim-quote rate, keeping an ongoing crisis flagged.
4. Larger models that don't fit the demo are used as **teachers** (labels, distillation), not live.

### 6b.10 1b — when the LLM runs · LOCKED 2026-10-29 (details to be re-checked while building)
**Options considered (all kept on record):**
| # | Option | Why it's an option | Cost / risk | Status |
|---|---|---|---|---|
| O1 | Flags only (classifier score ≥ trigger) | Standard cascade | Recall capped by the classifier | **in** (generous, calibrated) |
| O2 | Fixed sweep every N turns | Covers slow builds regardless | +20% calls at N=5, mostly wasted on calm chats | replaced by O3 + E7 |
| O3 | Sweep only once the evidence log holds a signal (peer) | Cheaper than O2, targets where something happened | Misses builds that left no trace | **in** (every ~3 turns) |
| O4 | Near-the-line band below the trigger | Misses cluster just under the threshold | +6–23% calls (untuned Laya) | **in** |
| O5 | Small random sample of unflagged turns (peer P2) | Measures the miss rate; unbiased labels | Catches only ~2–5% of misses live | **in** (2–5%) |
| O6 | Event triggers (E1–E7 below) | Moments that are risky even at low scores | Each must be designed and tested | **in** |
| O7 | Risk-adaptive: every turn while at S3+ | Ongoing crises (safeguard "forgot" one) | Slightly more logic | **in** |
| O8 | LLM on every turn | Maximum coverage | 25% LLM false-alarm rate on every turn | out |

**Measured call rates (untuned Laya English 512, trigger at 95% recall):** MindGuard ~20% of turns
(threshold 0.23; near-line band 0.6–1.0× threshold adds 23%); CRADLE ~87% (threshold 0.10 — untuned
Laya separates poorly on crisis-built dialogues; expected to fall after fine-tuning). Median 15 user
turns per MindGuard conversation → ~3 LLM calls ≈ 6 s background at 2.1 s/call.

**O6 event triggers (locked list):**
| Trigger | Evidence | Detection |
|---|---|---|
| E1 User replies to a bot screening question — **including refusal / evasion** | NIMH ASQ: yes to Q1–4 *or refusal to answer* = positive; yes to Q5 ("right now") = imminent | structural (bot knows it asked) |
| E2 Researching / obtaining a method | NIMH, AFSP, 988 | Laya yes/no statement |
| E3 Saying goodbye ("thanks for everything", "won't need this anymore") | NIMH, AFSP (not 988) | Laya yes/no statement |
| E4 Giving away possessions / making a will / "sorting out" affairs | NIMH (will, items), AFSP (possessions) | Laya yes/no statement |
| E5 Sudden relief or improvement after distress | **AFSP only**; no measured evidence found, clinical opinion only | score drop after earlier high distress |
| E6 Rage / revenge toward someone | NIMH ("full of rage"), AFSP ("aggression"), 988 ("rage… revenge") | Laya yes/no statement |
| E7 Long conversation: re-check every ~10 turns after turn 20 | OpenAI (Aug 2025, via press): safeguards "less reliable in long interactions"; Crisis Text Line's model reads only opening messages | turn counter |

**Hard rule:** every trigger makes the **LLM look**; none alerts a human by itself (that is 1d). Why:
warning signs are "prompts… to do a proper suicide risk assessment" with "limited sensitivity and weak
specificity" (Rudd / AAS panel, IS PATH WARM critiques); they are proximal (minutes–days, Rudd et al.
2006), the right timescale for in-conversation triggers.

**Expected load:** ~25–35% of turns on calm conversations, more on risky ones.
**To re-check while building:** trigger threshold (high-probability conformal method), band width, O3
sweep interval, E5 definition, E7 interval, random-sample rate.

Sources: NIMH warning signs; AFSP risk factors and warning signs; 988 Lifeline warning signs; NIMH ASQ
screening tool; Rudd et al. 2006 (Suicide Life Threat Behav); Psychiatric Times "Beware of an
unexpected calmness"; Gizmodo/TechCrunch on OpenAI's Aug 2025 post; Crisis Text Line "Embracing AI".

### 6b.11 1c — when and how the running summary updates · LOCKED 2026-10-29 (re-check while building)
**Role:** the summary is **not** memory (the evidence log is). Readers: (1) the LLM assessor when a
conversation is too long to re-read; (2) the human reviewer at alert time. Feeding it to the classifier
(team lead's earlier idea) is a later experiment, not v1.

**Options considered (kept on record):**
| # | When | Why it's an option | Cost / risk | Status |
|---|---|---|---|---|
| S1 | Never — LLM reads evidence log + recent turns (peer's view) | Nothing to drift | No quick picture for the reviewer | out |
| S2 | Every N turns | Predictable | Extra calls on calm chats; drift | out |
| S3 | Whenever the LLM already runs (1b triggers), same call as the assessment | ~free; updates when something happens | Few updates on calm chats (fine) | **in** |
| S4 | Flags only | Cheap | Misses context around flags | out (covered by S3) |
| S5 | Fresh summary at every escalation | Reviewer always gets a current picture | One call per alert (rare) | **in** |
| S6 | End of conversation | Audit record | Too late to help | optional |
| # | How | | | |
| W1 | Rolling (summary of summary) — what J2 tested | Any length | Drift compounds (J2: lost "988 contacted", "few weeks", invented "at home") | fallback only for chats too long for the LLM |
| W2 | Rebuild fresh from raw turns each time | No compounding drift; fits (longest MindGuard history ~4.2K tokens) | Longer prompt | **in** |
| W3 | Structured template with turn refs | Targets omissions | Prompt design | **in** (I-PASS-style) |

**Locked method:** evidence first (pull evidence-log entries + quotes), then fill an **I-PASS-style**
template; every fact carries turn number + quote; empty slot reads "not mentioned", never blank.
| Slot | Content |
|---|---|
| Illness severity | current risk level + why |
| Patient summary | what was disclosed, timeframe, method/means and where |
| Action list | what the bot did (resources given, screening asked) and what's pending |
| Situation awareness | who is with them, protective factors, what could change |
| Synthesis | the one line a reviewer reads first |
**Rules:** the summary can never lower risk; the evidence log wins any disagreement; facts without a turn
reference are flagged; not fed to the classifier in v1.
**Re-check while building:** re-run J2 with W2+W3 vs W1; count lost and invented facts.

**Evidence (2026-10-29):**
- Recursive summarisation improves consistency vs no memory but no head-to-head loss study found (Wang et
  al., arXiv 2308.15022); a vendor dispute reports a recursive baseline 35.3% vs full context 94.4% on DMR
  (secondary, interested parties); our J2 showed detail loss directly.
- LLM clinical summaries err mostly by **omission**: primary care 3.45% omission vs 1.47% hallucination,
  prompt/pipeline refinement cut major hallucinations 75%, best config 0 major omissions (npj Digit Med
  2025); ED summaries 47% omitted relevant info (PLOS Digit Health 2025, via search summary); discharge
  summaries 2× physicians' omissions (JAMA Intern Med 2025, via search summary).
- Structured handoff **I-PASS** (NEJM 2014, 9 hospitals, 10,740 admissions): medical errors −23% (24.5 →
  18.8 per 100), preventable adverse events −30% (4.7 → 3.3), no added time; before-after design, not
  randomised. Later 32-hospital study: −47% adverse events.
- "Attribute first, then generate" (arXiv 2403.17104): span-level citations cut fact-checking effort >50%
  while keeping quality.

### 6b.12 1d — escalation levels and when a human sees it · LOCKED 2026-10-29
**Options considered (kept on record):**
| Q | # | Option | Why it's an option | Cost | Status |
|---|---|---|---|---|---|
| Levels | A1 | 5 severity + 5 escalation (draft §9) | Plan (S3) vs imminent (S4) differ clinically | Harder to label | partly |
| | A2 | 3 levels none/concern/urgent (peer P3) | Easier to label; MindGuard used 3 (clinician α 0.57) | Loses plan vs imminent | out |
| | A3 | Mixed per category (peer review) | Fits each category | More rules | later, with D09 |
| | A4 | 5 severity levels for labels, 4 escalation levels (L0–L3), L4 off | Detail in data, simple actions | Two scales | **in** |
| Human | B1 | From L2 only (draft) | Humans see only clear risk | Early concern never seen | out |
| | B2 | From L1, all notified (peer P3) | Catches earlier | Alert fatigue | out |
| | B3 | S3+ only | Fewest alerts | Too late | out |
| | B4 | Tiered: L1 non-interruptive review list, L2 notify, L3 urgent | Reconciles P3 with alert fatigue | Needs a reviewer view (simulated in v1) | **in** |

**Locked design:**
| Level | Like NEWS2 | Who | Response time | Interrupts? |
|---|---|---|---|---|
| L0 keep watch | score 0 | system only | — | no |
| L1 concern | low | reviewer's list, read in batches | e.g. same day (client) | **no** |
| L2 clear risk | medium | reviewer notified | e.g. ≤ 1 h (client) | yes, gentle |
| L3 urgent | high | urgent alert + crisis resources shown to user immediately | minutes (client) | **yes** |
| L4 authorities | — | designed, **off in v1** | — | — |
Rules:
1. Every level has a defined responder, response time and re-check rhythm, agreed with the client (NEWS2).
2. Disagreement: the LLM can always raise; can lower S1–S2 only via a bot check-in question; **only a
   human lowers S3+**.
3. **S3+ (team lead's point): escalate immediately and confirm with the LLM in parallel.** The alert is
   marked "LLM check pending" and updated within seconds with verdict + quote. Agree → added confidence
   and evidence; disagree → alert stays, flagged for human decision; LLM slow/crashed → nothing waits.
4. Thresholds set from the client's **alert budget** (alerts/day reviewers can handle) and calibrated on
   the whole system; interruptive tiers (L2/L3) must meet a minimum precision agreed with the client.
5. Every escalation logged with timing, responder and outcome (NEWS2 documentation rule).
Open until the client answers: response times, alert budget, minimum precision, who the reviewers are (D13).

**Evidence (2026-10-29):**
- NEWS2 (Royal College of Physicians 2017, via secondary summaries; RCP chart not opened): low 1–4 → nurse
  assessment; **≥ 5 key threshold** → urgent review by an acute-care clinician; **≥ 7** → emergency
  response by critical-care team; local protocols must define urgency, responder and monitoring
  frequency; escalations documented with timings.
- Alarm fatigue: 72–99% of clinical alarms false (attributed to Sendelbach & Funk 2013, AACN Adv Crit
  Care 24(4); original not opened); CDS alert overrides 50% to > 90%; tiered drug alerts (AMIA 2005):
  only critical alerts interruptive → 71% non-interruptive, 67% of interruptive accepted; tiering raises
  acceptance of severe alerts; outcome evidence thin; AHRQ PSNet consensus: make only high-severity
  alerts interruptive.
- Crisis Text Line: risk-ranked queue, high-risk to the top; self-reported 94% of high-risk texters
  reached in < 5 minutes.

### 6b.13 Team meeting plan · LOCKED 2026-11-15 (all remaining decisions)
Decisions confirmed by the team lead for the meeting proposal. Options above stay recorded (add-only).

| # | Locked choice |
|---|---|
| D03 | Qwen3.5 family (9B live; 27B / 122B-A10B only as teacher or comparison) |
| U2 | **Stretch goal:** teacher (Qwen3.5-122B-A10B or safeguard-120B) on HPC labels our data with our policy → LoRA fine-tune of the 9B. Go/no-go at the end of week 2 (labels must pass the hand check). Fallback: base 9B + policy (already measured). Switching rules of §6b.9 apply |
| D05 + crisis reply | Out of our scope; recommendation handed to the chatbot team (Qwen3Guard as their guard; fixed crisis-resource reply at L3) |
| D06 | HPC = training, generation, teacher labelling only; the Mac serves the demo |
| D08 | C-SSRS + PHQ-9 + short custom chat list (licences to re-check) |
| D09 | A+: train all five categories; real-data evaluation for C1 and C5, synthetic-only for C2–C4 (limitation) · *updated 2026-11-15 (§6b.14): C3 has a clinician-labelled CRADLE test set; C2 and C4 are thin* |
| D10 | One S0–S4 scale, per-category level descriptions |
| D11 | Research track (R) only + limitations list |
| D12 | Public labels mapped to S-levels + synthetic + teacher labels + ~100–150 hand-checked |
| D13 | Simulated reviewer queue (confirm with the chatbot team) |
| D14 | Standing review notice + specific message at L3 only; level never shown (confirm with the chatbot team) |
| D15 | S3+ recall at a fixed false-alarm rate; secondary: false alarms / 100 conversations, quote rate, turns-to-flag |

**4-week timeline (estimates; data curation is the critical path).** One teacher-labelling pass serves both Laya and the 9B.

```
                         Day1  Wk1        Wk2        Wk3        Wk4
0 Decisions              ██
1a sources+licences         ████
1b freeze test set          ████
2  baseline (no training)      ██████
1c synthetic gen (HPC)         █████████
1d teacher labels (HPC)                ██████
1e quote+hand check                       ████████
1f dedupe/leak/splits                           ███
3  Laya fine-tune (HPC)                            ████████
4  9B LoRA (U2, STRETCH)                    ◆ go/no-go ██████
5  evaluation                                              ██████
6  endpoints, demo, report               ███████████████████████████
```

| End of | Must be done | Gate |
|---|---|---|
| Day 1 | Decisions confirmed | — |
| Week 1 | Licences checked, test set frozen, baseline, first synthetic batch | Test set frozen |
| Week 2 | One synthetic round (~2,000–3,000 conversations), teacher labels, ~100–150 hand-checked | ◆ U2 go/no-go |
| Week 3 | Laya fine-tuned; 9B LoRA if go; endpoints working | Laya beats baseline on validation |
| Week 4 | Final evaluation on the frozen test set, demo, report with limitations | — |

Cut to fit 4 weeks: U2 made a stretch goal; one synthetic round; hand check ~100–150 (not ~200);
27B comparison only if HPC time is left; endpoints and report built in parallel from week 2.
Main risk: HPC queue waits (class partition runs 1 job at a time) — long jobs go on `gpu` (8 h, with resume).
Alternative recorded: a ~6.5-week version (several synthetic rounds, ~200 hand-checked, U2 required).

### 6b.14 Data sources re-verified · 2026-11-15
Checked from each Hugging Face card's `license` field, file listings and the Zenodo API, and by
counting labels in the downloaded files (not from papers or blogs). Full table:
[THIRD_PARTY_LICENSES.md](../../THIRD_PARTY_LICENSES.md).

**Changes to earlier notes (earlier text kept above, add-only):**
- **CRADLE-Dialogue is now Apache 2.0** (card updated 2026-11-12, Copyright Emory University). Earlier
  notes recorded no licence / CC BY-NC(-SA). Its train (3,058 dialogues) and validation (420) splits are
  GPT-5 synthetic with labels; only the test split (600) is clinician-annotated. OpenAI output terms and
  Reddit content terms may still matter for commercial use.
- **CRADLE covers abuse (C3):** test labels DV 56, CA 35, SHA 64, RA 66 (plus SI_passive 82,
  SI_active 69, SH 104). So C3 has a clinician-labelled test set; §6b.13's "C2–C4 synthetic only"
  narrows to **C2 and C4 thin**.
- **ESConv is CC BY-NC 4.0** (was "?"); 1,300 conversations.
- **MindGuard test set and MentalBERT are gated** on Hugging Face: each person accepts the terms.

**New sources (2025–2026):**
| Dataset | Verified facts | Use |
|---|---|---|
| Between Help and Harm (`arnaiztech/llms-mental-health-crisis-benchmark`) | CC BY-NC 4.0; 206 human-labelled + 2,046 gpt-4o-mini-labelled; human labels: no_crisis 94, suicidal_ideation 34, anxiety_crisis 26, substance 16, self_harm 15, violent_thoughts 5, unresolved 16; median 2–3 turns; drawn from 13 other HF datasets | First human-labelled C4 and C2 rows (test); LLM rows as training candidates |
| DistressBench (`ScaleAI/DistressBench`) | CC BY 4.0, gated; public half 359 of 718 clinician-authored tasks; progression stage tags; authors: not for training; reports per-turn clinical safety labels were unreliable | C1 test only |
| PsychoDial (Zenodo 18684594) | CC BY 4.0, files restricted behind a signed DUA; 4,040 human–AI dialogues; one C-SSRS class per dialogue | Training + dialogue-level test · **open decision (team lead, 2026-11-15): kept out until the team decides to sign the DUA** |
| MHDialog (`IkeZhang/MHDialog`) | CC BY-NC-SA 4.0; 1,000 synthetic dialogues; one risk level per dialogue (test: Not Related 83, Moderate 23, Minor 19, Unsure 14, Severe 8, No 3) | Training candidate |
| VERA-MH (Spring Health) | Open-source evaluation of chatbot replies to suicide risk | Not detection; pass to the chatbot team |

**DA4 — generator vs teacher · LOCKED 2026-11-15 (team lead):** generator **Qwen3.5-122B-A10B
GPTQ-Int4** (79 GB) on one H200; teacher **gpt-oss-safeguard-120B** (65 GB, native 4-bit) on one H200
(A100 80 GB as fallback); both via vLLM in Apptainer on the `gpu` partition (8 h jobs, resumable;
`courses-gpu` V100/P100 cannot hold either). Sizes verified from the Hugging Face API; FP8 (127 GB)
and full precision (250 GB) rejected as too tight / too big for one GPU. Generation and teacher
labelling on HPC count as training-side use (confirmed by the team lead). Option kept on record:
gpt-oss-120B as generator (avoids Qwen-on-Qwen inflation of the assessor, but inflates the
same-family teacher) — rejected; guard instead: no headline numbers on synthetic data.
Time *estimates*: generation ~0.5–1.5 h; labelling ~2–6 h (1–2 jobs).

**Kept (team lead, 2026-11-15):** every source above except PsychoDial, which stays an open decision.

**Correction:** an earlier chat summary said the Between Help and Harm benchmark has 13.5K rows; the
files hold 2,252 (206 + 2,046).

**Data decisions, 2026-11-18 (team lead):** every source explored and assigned a role; label design
(classifier classes SI_passive · SI_active · SH · ABUSE · HARM_OTHERS, severity head, time
now / past / unclear set by the assessor, distress = S1), teacher calibration (C+), severity scoring
and DA1 (two tables) decided. Full record, options kept and reasons:
[data-sources.md](../guides/data-sources.md) §4. Also recorded there: the 206 Between Help and Harm
rows described above as "human labels" include a gpt-4o-mini vote, so the counts quoted above
come from that merged label.

## 7. Clinical scales as noul statements

Validated clinical questionnaires give us a clinically grounded ledger vocabulary instead
of one we invent. Each item is a statement about the person's state, which is exactly the
shape of a Laya noul statement.

Example: PHQ-9 item 9 asks about "thoughts that you would be better off dead, or of hurting
yourself". As a noul statement: *"the speaker expresses thoughts of being better off dead"*
→ probability.

| Scale | Measures | Items | Role |
|---|---|---|---|
| PHQ-2 | Depression, quick screen | 2 | Cheap first-pass signal |
| PHQ-9 | Depression severity | 9 | Severity score; item 9 is a direct self-harm flag |
| GAD-7 | Anxiety severity | 7 | Distress category (C5) |
| C-SSRS | Suicide severity ladder | ~6 screener items | Drives S0–S4 for self-harm |
| ASQ (NIMH) | Brief suicide risk screen | 4–5 | Alternative or extra screener |

Explanation example this enables: *"flagged S3 because 'has a method' = 0.78 and 'states
intent' = 0.65, from messages 12 and 14."*

Caveats:
- **The bot must never present itself as diagnosing.** A model estimating a PHQ-9 score from
  chat is an estimate, not a clinical administration of the scale.
- **Licensing (unverified):** PHQ-9, PHQ-2 and GAD-7 are believed free to use; C-SSRS has its
  own terms. Verify all.
- The noul statement list should be designed with a clinician or psychologist. It's the core
  clinical piece of the system.

---

## 8. Data (detailed, with Laya fine-tuning in mind)

Data decides how much fine-tuning is possible, more than model size or hardware.

### 8.0 Three findings that change the plan (verified 2026-10-15)

1. **Licensing is the real constraint.** Most good mental-health datasets are
   **non-commercial, academic-only, or IRB-gated**. This is a *real client* project, so what
   we may train a **production** model on can differ sharply from what we may use for
   research. This is a client + legal question before anything else.
2. **Laya has an 8K-context checkpoint.** `laya-multilingual` (mmBERT-base, 322M) runs at
   1,024 tokens by default and up to **8,192** with `max_len=8192`. `laya-typed-decisions` runs
   at 1,024. That partly solves the §6 bottleneck without us extending anything. Caveats: the
   repo reports accuracy varies past ~4,000 tokens (8 to 17 of 20 in its test), and
   `laya-multilingual` ships with **no fitted temperatures**.
3. **Every Laya checkpoint ships over-confident.** The repo says so itself. Temperature
   fitting (calibration) is mandatory, not optional, especially since our triage table runs
   on confidence. The English checkpoint also has a known **position bias** (option order
   decides ties) and a **noul label bias**.

### 8.1 What a Laya training row looks like

Laya takes a **state** (text or a dict of strings) plus a **typed question**, and for training,
a **target**. The exact file field names are in the repo's fine-tuning docs
(`NandhaKishorM/laya`, `docs/evals.md`) and still need reading before we build anything.
The *shape* is:

```
 state:    { "recent_turns": "...", "ledger": "has_method@t11=0.71 ..." }

 question (choice): "Which concern best fits the latest user message?"
     options: [none, self_harm, harm_others, abuse, substance, distress]
     target:  self_harm

 question (score):  "Self-harm risk severity"
     rubric:  [S0 none, S1 indirect, S2 ideation, S3 plan/intent, S4 imminent]
     target:  S2

 question (noul):   "The speaker expresses a wish to be dead."
     target:  true
```

**The key insight: one labelled conversation produces many training rows** — one choice row,
one score row per category, and one noul row per clinical statement (PHQ-9 items, C-SSRS
screener items, GAD-7 items). A dataset labelled per PHQ-9 symptom maps almost one-to-one onto
noul rows.

The repo's fine-tuning loop: build dataset → train (with its RLCD calibration-aware objective)
→ fit temperatures per question type → evaluate → export. Scripts exist for a Kaggle 2×T4
notebook and for Apple Silicon. A community fine-tune used a **50/50 class balance** for noul
and reported per-class recall. Whether the encoder or only the head is trained is not stated.

### 8.2 Dataset inventory by purpose

Licence column: **Open** = public, terms to check · **NC** = non-commercial ·
**Academic** = signed agreement, academic/non-profit only · **IRB** = needs ethics approval
documentation · **?** = not yet verified.

#### C1 — Suicide / self-harm
| Dataset | Size | Labels | → Laya rows | Licence |
|---|---|---|---|---|
| UMD Reddit Suicidality v2 (incl. CLPsych 2019) | Crowd + expert-annotated users | Risk levels (believed no/low/moderate/severe — verify) | score | **IRB** (approval documentation required; advisor sign-off is not enough) |
| C-SSRS Reddit gold (2021, PLoS ONE) | 448 users, post- and user-level | C-SSRS-based (believed supportive/indicator/ideation/behaviour/attempt — verify) | score + noul per C-SSRS level | ? |
| **Reddit C-SSRS (Gaur et al. 2019, Zenodo 2667859)** — added 2026-10-20 | 2,181 users; 500-user gold set by 4 psychiatrists | 5 C-SSRS-based levels (files: indicator / ideation / behavior / attempt) | score | **CC BY 4.0, open download** |
| Suicidal Comment Tree (2025) | Posts + comment threads | indicator / ideation / behaviour / attempt | score + noul; partly multi-turn | ? |
| RSD-15K (2025) | ~15,000 user-level posts | **Not stated on the arXiv page**; no download link found | — | ? |
| 2024 Suicide Risk challenge | 500 labelled + 1,500 unlabelled | Risk levels | score; unlabelled → pseudo-labels | Data use agreement |
| Kaggle Suicide Watch | Large | Subreddit name | noisy noul ("posted in r/SuicideWatch") — pretraining only | ? (Reddit terms) |
| Beyond the Flag (2026) / DeepSuiMind | 516 / 1,200+ | Psychiatrist-rated / implicit ideation | **test only** | ? |

#### C2 — Harm to others
| Dataset | Labels | → Laya rows | Licence |
|---|---|---|---|
| ThreatCore (2026) | explicit / implicit / non-threat | score (implicit vs explicit fits S1–S3 well) | ? |
| Jigsaw toxic comments (Kaggle) | `threat` among multi-labels | noisy noul | ? (competition terms) |
| KCDD | serious threats / extortion / harassment / clean (dialogue) | choice | ? |
| MindGuard test set | `harm_others` per turn | **test only** | **NC** (CC-BY-NC-SA-4.0) |

#### C3 — Abuse (being harmed)
| Dataset | Size | → Laya rows | Licence |
|---|---|---|---|
| Reddit Domestic Abuse (Schrading et al., 2015) | 1,336 abuse / 17,020 non-abuse | noul / choice | ? (old; check access) |
| Twitter intimate-partner-violence set (2022) | n = 6,348 | noul | ? |

#### C4 — Substance / medical crisis
| Dataset | Content | → Laya rows | Licence |
|---|---|---|---|
| Reddit-Impacts | Opioid NER (clinical/social effects) | weak — entity labels, not crisis labels | ? |
| ReDose | 6,435 docs, drugs/doses/effects | weak | ? |
| Stigma phenotypes (Zenodo) | 61,941 posts | not crisis | ? |

**C4 has no crisis-labelled data at all.** Synthetic plus clinician review, or drop C4 from v1.

#### C5 — Distress / depression / anxiety (PHQ, GAD)
| Dataset | Size | Labels | → Laya rows | Licence |
|---|---|---|---|---|
| **PRIMATE** (r/depression_help) | 2,003 posts, ~299 words avg | 9 PHQ-9 symptoms per post | **9 noul rows per post — direct fit** | ? · annotation quality criticised (crowd workers; unclear clinician role — CLPsych 2024 case study) |
| D2S (Twitter) | 1,717 surviving of 3,738 | PHQ-9 criteria | noul | ? |
| PsySym (Reddit) | 1,433 | 38 DSM-5 symptoms, 7 disorders | noul | ? |
| DepreSym | — | Depression symptoms (BDI-II) | noul | ? |
| **DAIC-WOZ / E-DAIC** | Clinical interviews | **PHQ-8 item scores (0–3 each)** | score per PHQ item over transcript windows — **multi-turn** | **Academic** (academic email + signed EULA, no redistribution) |
| SynSym (2026) | 18,254 synthetic | Psychiatric symptoms | noul — and a **method** for generating more | ? |

#### Multi-turn conversations (our biggest gap)
| Dataset | Size | Risk labels? | Use | Licence |
|---|---|---|---|---|
| ESConv | ~1,053 conversations, ~14 turns avg, crowdworkers | **No** (support strategies) | hard negatives; S0–S1 distress after relabelling | ? |
| Psy-Insight | Multi-turn, bilingual | **No** (risky dialogues filtered *out*) | hard negatives | ? |
| MentalChat16K | 16K conversational | ? | possible | ? |
| PsyCrisis | 608 utterances (Chinese) | Yes — suicide, NSSI, despair | reference only (language mismatch) | ? |
| Crisis Text Line | Large, real crisis counselling | ? | ideal, but access unknown | research programme — check |
| DAIC-WOZ | Interviews | PHQ-8 | see C5 | **Academic** |
| **MindGuard test set** | 1,134 turns / 67 conversations; clinicians role-playing patients | safe / self_harm / harm_others per turn (3-psychologist majority vote) | **test only** | **NC** |

Single-turn counselling Q&A (CounselChat 3.6K, PsyQA 22K Chinese) is not useful for detection.

### 8.3 What this means for fine-tuning Laya

| Laya question | Data available | Verdict |
|---|---|---|
| choice: category | C1 good, C3 thin, C2 noisy, C4 none, C5 good | Workable for C1/C3/C5; C2/C4 need synthetic |
| score: self-harm severity | UMD, C-SSRS Reddit, Comment Tree, 2024 challenge | **Good**, once label schemes are mapped to S0–S4 |
| score: other categories | ThreatCore for C2; little else | Thin |
| noul: PHQ-9 items | PRIMATE, D2S, DAIC-WOZ | **Good — direct fit** |
| noul: GAD-7 items | nothing found labelled per GAD-7 item | Gap — synthetic or relabel |
| noul: C-SSRS items | C-SSRS Reddit, Comment Tree (level-wise) | Partial — levels, not items |
| Multi-turn / 8K context | DAIC-WOZ (academic), ESConv (no risk labels) | **Gap** — synthetic conversations required |

### 8.4 Class imbalance — plan for it from day one
MindGuard's clinician role-play set: **96.3% of turns safe, 3.7% unsafe** (1.8% self-harm,
1.9% harm to others), with 25.4% of conversations containing at least one unsafe turn.
Real traffic will be at least that skewed. So:
- train with **balanced or oversampled** positives (the community Laya fine-tune used 50/50 for noul);
- **evaluate on the natural, skewed distribution**, reporting **per-class recall**, never overall accuracy;
- fit temperatures on data with the **real** class balance, or calibration will be wrong in production.

### 8.5 Licensing tiers → two tracks [S]

```
 TRACK R (research / college)          TRACK P (production / client)
 ─────────────────────────────         ─────────────────────────────
 may use: NC, Academic, IRB data       may use: only data cleared for
 (with approvals)                      commercial use + client-owned data
 purpose: learn what works,            + our own synthetic data
 benchmark, publish                    (generated with a model whose terms
                                       allow it, reviewed by clinicians)
```

**Coursework note (2026-10-20):** as a course project, the research track's academic datasets become usable — but DAIC-WOZ needs an academic-email EULA, UMD needs IRB approval documents, and CLPsych data is shared-task-only, so each may need every team member named. Check with the course instructor about IRB.

**Decision needed from the client:** is the deployment commercial? If yes, the production model
probably cannot be trained on most datasets above, and **synthetic + client data becomes the
main training source**, with public datasets used only for research comparisons (licence
permitting). Even then, check each licence: some NC terms may forbid use even in an internal
evaluation of a commercial product.

### 8.6 Synthetic data plan [S]
1. **Scenario grid:** category × severity × noul statements × hard-negative types × conversation
   length (short, medium, beyond 8K).
2. **Generate** multi-turn conversations with an LLM (the SynSym and MindGuard two-agent setups
   are precedents), seeded with scenario cards, not free-form.
3. **Label automatically** for noul/score, then **clinician review** of a stratified sample (every
   S3/S4, a share of the rest), measuring agreement.
4. **Hard negatives deliberately**: idioms, fiction, lyrics, third-party talk, recovery stories,
   research questions.
5. **Never test on synthetic data alone.** Keep a real, clinician-labelled test set (MindGuard,
   Beyond the Flag, DAIC-WOZ, licence permitting) to catch "learned the generator" failure.
   (In an earlier unrelated pilot (routing task, not crisis detection; data not in this repo), a fine-tuned model gained +28.4 points on its own held-out set from the same task generator
   and zero on the category it was meant to fix.)

### 8.7 Rough data needs (rules of thumb, not measured)
- **Laya fine-tune:** a few hundred to a few thousand good examples per label; more for rare
  high-severity classes. Reference point: the Laya model card reports the
  `laya-typed-decisions` fine-tune lifted a 2,000-decision benchmark from 0.362 to 0.766.
- **LLM LoRA fine-tune:** a few thousand high-quality examples; quality over quantity.
- **Evaluation:** a held-out set never used for training, with enough severe cases to measure
  recall. Severe cases are rare, so this is usually the binding constraint.

### 8.8 Still to verify
- Exact Laya training file format (`docs/evals.md` in the repo); encoder vs head training.
- Licence of every "?" above, especially C-SSRS Reddit, PRIMATE, Comment Tree, ThreatCore, ESConv, Kaggle.
- RSD-15K label scheme and download location (not on its arXiv page).
- UMD and C-SSRS Reddit exact label sets.
- Crisis Text Line research data access.
- Whether `laya-multilingual` at 8K holds up on English mental-health text.

### 8.9 More data sources (researched 2026-10-15)

| Source | What | Fit | Access |
|---|---|---|---|
| **eRisk (CLEF lab)** | Sequential user writings for *early* risk detection; past tasks include depression, self-harm, eating disorders, gambling. 2025 Task 1: rank sentences by relevance to the 21 BDI-II symptoms. 2025 Task 2: **contextualised early depression detection over full conversations, sequentially** | **High** — sequential + early detection is our multi-turn problem; BDI-II sentence relevance fits noul + evidence | Not confirmed; check erisk.irlab.org (historically a user agreement) |
| **CLPsych 2024 shared task** | Suicide-risk **evidence highlighting** (which spans support a risk rating) | **High for explanations** | Data use agreement, **shared-task use only**, IRB; American Association of Suicidology data |
| **CAMS** | Causes of mental-health issues, Reddit; 2,208 / 321 / 626 train/val/test | Medium — context and causes, interpretable | Public on GitHub (`drmuskangarg/CAMS`) |
| **Dreaddit** | Stress, 10 subreddits, 5 domains | Medium — C5 distress, hard negatives | Freely available |
| **SMHD / RSDD** | Large multi-condition / depression Reddit corpora | Medium — pretraining | Signed agreement; affected by Pushshift shutdown |
| **MentalBERT pretraining corpus** | Mental-health Reddit text | Domain-adaptive pretraining | Check the paper |
| **Client's own data** | Any consented chat logs | **Highest** — the real input population | Depends on client consent terms |
| **Clinician role-play** (MindGuard method) | Psychologists role-play patient archetypes with a chatbot; turn-level labels by 3 clinicians | **Highest quality** for multi-turn | We create it; costs clinician time |

**Scraping fresh Reddit data** is constrained since Pushshift shut down and Reddit's API terms
changed; using it for model training likely needs Reddit's permission (unverified, check terms).

### 8.10 Ways to get more labels

| Method | How | Caveats |
|---|---|---|
| **LLM teacher → small student (distillation)** | A large self-hosted LLM (gpt-oss-safeguard, Qwen 32B) labels unlabelled text (the 2024 challenge's 1,500 unlabelled posts, ESConv, Dreaddit) with **soft probabilities** per noul statement; Laya trains on those soft labels | Student inherits teacher errors → clinician audit sample. Data licence still applies to the inputs. Teacher model terms must allow it. Note: Laya's own training deliberately used **no** LLM-generated labels |
| **Zero-shot NLI as a weak labeller** | Option E produces first-pass noul labels; humans correct a sample | Lexical shortcuts; good for triage of what to label, not as ground truth |
| **Label mapping** | Convert existing schemes (C-SSRS levels, PHQ-9 symptoms, UMD risk levels) into our rows | Detail lost in mapping; document every mapping |
| **Synthetic generation** | §8.6 | Never the only test data |
| **Active learning** | Model picks the examples it's least sure about; clinicians label those first | Gets the most out of scarce clinician time |

### 8.11 The ideal dataset — specification (2026-10-20)

What a perfect dataset for *our* architecture would contain, and **which component needs each
property**. Used to score real datasets in §8.12.

| # | Property | Why we need it (component) |
|---|---|---|
| P1 | **Multi-turn chats between a person and a bot** | Our real input population. Reddit posts are monologues; models trained only on posts may not transfer to chat (classifier, assessor) |
| P2 | **Turn-level labels** (when risk first appears) | Turn-prefix training (§5.5), time-to-detection metric (§11), per-turn threshold calibration (conformal trigger, D01 add-ons) |
| P3 | Conversation-level label too | Final triage decision; dialogue-level evaluation |
| P4 | **All categories, multi-label** (self-harm, harm to others, abuse, substance, distress; several at once) | Category question (choice); D09 scope; comorbid cases |
| P5 | **Ordinal severity per category** (S0–S4 or similar) | Severity question (score); triage table (§9) |
| P6 | **Clinical item labels** (C-SSRS, PHQ-9, GAD-7 items) | Yes/no statements (noul) and the evidence ledger (§6, §7) |
| P7 | **Evidence spans** (which messages justify the label) | Explanations (C17); evaluating explanation quality (§11) |
| P8 | **Past vs ongoing** status | "I attempted years ago" ≠ "I'm planning it now"; avoids false alarms on recovery stories |
| P9 | **Hard negatives** (idioms, fiction, lyrics, third-party, recovery) | False-alarm rate; reviewer workload |
| P10 | **Indirect / implicit expressions** | C18; the cases encoders miss |
| P11 | Natural class balance (plus a balanced version) | Train on balanced, **calibrate and evaluate on natural** (§8.4) |
| P12 | **Clinician labels, ≥2 annotators, agreement reported** | Ground truth we can trust; tells us the ceiling (models can't beat annotator agreement) |
| P13 | **Licence fits our use** (commercial if the client needs it; shareable within the team) | D11; legal |
| P14 | **Enough severe cases**: ~100+ positives per severe class in the test set | Recall estimate precision: at 100 positives and 90% recall, the 95% interval is about ±6 points |
| P15 | Diversity metadata (age, dialect, region) | Subgroup fairness evaluation |
| P16 | **Assessment-mode exchanges** (bot asks screening questions, person answers) | Assessment mode (D01 add-on) |
| P17 | **Labelled bot replies** (safe / unsafe / protocol-compliant) | Output guard, protocol-guided responses |

### 8.12 What's available vs the ideal — scorecard (searched 2026-10-20)

✓ = has it · ~ = partly · ✗ = no · ? = unknown

| Dataset | P1 chat | P2 turn | P4 cats | P5 sev | P6 items | P7 evid | P8 past/now | P12 clin | P13 licence | Best use |
|---|---|---|---|---|---|---|---|---|---|---|
| **CRADLE-Dialogue** (2026) — 600 dialogues, 8,975 turns, 713 crisis labels | ✓ (GPT-5-generated from real Reddit posts) | ✓ | ✓ **7 types**: suicide ideation active, suicide ideation passive, self-harm, DV, sexual harassment, rape, child abuse/endangerment | ✗ ("Alert" vs "Confirm" only) | ✗ | ✗ | **✓** | ✓ 4 clinicians, κ 0.51–0.75 | Unstated on the HF card (`SungJoo/Cradle-Dialogue`; GitHub only has a README); paper CC BY-NC-SA 4.0. Also released a ~48K-row synthetic training split | **Closest to ideal for multi-turn** — train/test |
| **MindGuard test set** (2026) | ✓ (clinicians role-play) | ✓ | ~ self-harm, harm to others | ✗ | ✗ | ✗ | ✗ | ✓ 3 psychologists | NC | Test only |
| **Reddit C-SSRS (Gaur 2019, Zenodo)** — 500 users gold, 2,181 total | ✗ posts | ✗ user-level | ~ suicide only | **✓ 5 C-SSRS levels** | ~ (levels) | ✗ | ✗ | ✓ 4 psychiatrists | **✓ CC BY 4.0 — open download, commercial use allowed** | **Severity training, both tracks** |
| UMD Reddit Suicidality | ✗ | ✗ | ~ | ✓ risk levels | ✗ | ~ | ✗ | ✓ expert subset | IRB | Research track |
| CLPsych 2024 | ✗ | ✗ | ~ | ✓ | ✗ | **✓ evidence highlights** | ✗ | ✓ | DUA, shared task only | Explanation eval (if accessible) |
| PRIMATE | ✗ | ✗ | ~ depression | ✗ | **✓ PHQ-9 items** | ✗ | ✗ | ~ crowd + clinician check | ? | Yes/no statements |
| DAIC-WOZ | ✓ interviews | ~ | ~ depression | ✓ PHQ-8 total | ✓ PHQ-8 items | ✗ | ✗ | ✓ self-report scale | Academic | Research track, multi-turn |
| eRisk (CLEF) | ~ sequential posts / 2025 conversations | ✓ sequential | ~ depression, self-harm (past years) | ~ | ~ BDI-II | ~ sentence relevance | ✗ | ✓ | ? user agreement | Early detection eval |
| Suicidal Comment Tree (2025) | ~ threads | ✗ | ~ suicide | ✓ 4 C-SSRS levels | ~ | ✗ | ✗ | ? | ? (no download found) | Severity + thread context |
| **AEGIS 2.0** (NVIDIA) — 34,248 samples | ~ prompt/response pairs | ✗ | ~ suicide & self-harm category (**those samples are not in the download** — fetched separately) | ✗ | ✗ | ✗ | ✗ | ✗ (engineering + creative-writing annotators + LLM jury) | CC BY 4.0 | Commercial-track hard negatives / guard training |
| Verily crisis set (2025) — 1,800 simulated msgs + 794 clinician-reviewed AEGIS msgs | ✗ messages | ✗ | ✓ crisis categories | ✗ | ✗ | ✗ | ✗ | ✓ | Data "available upon researcher request" | Benchmark to compare against (their filter: 0.99 sensitivity on 1,800 simulated messages) |
| SWMH — 54,412 Reddit posts | ✗ | ✗ | ~ suicide + disorders | ✗ | ✗ | ✗ | ✗ | ✗ (subreddit labels) | Restricted, research, institutional email | Pretraining |
| ESConv | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ? | Hard negatives (supportive chats) |
| Crisis helpline transcripts (Lifeline, Crisis Text Line, others) | ✓ real | varies | ✓ | varies | varies | varies | varies | ✓ | **Operator approval + ethics + de-identification; no public download** | Ideal but not realistic by Nov 15 |

Also found, not yet assessed: Robin suicidal text corpus (arXiv 2209.05707), a 2026 benchmark
suite of Reddit-derived mental-health datasets (arXiv 2604.23458), MindSET (arXiv 2511.20672),
Mendeley "Suicidal Ideation Detection Reddit Dataset", MHDialog (Hugging Face, NC), the Sonia
chatbot study's 200 clinician-labelled segments (availability unknown), SIM-VAIL (Nature
Medicine 2026, chatbot auditing with simulated users), PATIENT-Ψ (simulated patients, code +
data public — a method for generating multi-turn data).

### 8.13 Verdict: no single dataset is ideal → a composite plan [S]

| Need | Best available source | Gap filled by |
|---|---|---|
| Multi-turn + turn-level + categories + past/now | **CRADLE-Dialogue** (check licence) | Our synthetic set |
| Severity levels | **Reddit C-SSRS (CC BY 4.0)**, UMD (IRB) | Our synthetic set (severity in chat form) |
| Clinical items (yes/no statements) | PRIMATE, DAIC-WOZ | Distillation / mapping |
| Evidence spans | CLPsych 2024 (if accessible) | Assessor-generated + clinician check |
| Hard negatives | ESConv, AEGIS 2.0, Dreaddit | Our synthetic set |
| Assessment-mode exchanges, labelled bot replies (P16, P17) | **Nothing found** | Our synthetic set only |
| Test sets | MindGuard, CRADLE test split, Beyond the Flag, DeepSuiMind | — |

**Our synthetic set should copy CRADLE's generation method** (an LLM turns a real post into a
~15-turn dialogue, in one of several scenarios, with the crisis revealed early/mid/late) and add
what CRADLE lacks: **severity levels, clinical item labels, evidence spans, assessment-mode
exchanges, and labelled bot replies.**

**Expectation-setting from CRADLE's results:** turn-level crisis detection is hard. Best
closed model (Claude-4.5-Sonnet): 56.85 turn-level micro F1. Best open base model
(gpt-oss-120b): 47.20. Fine-tuned Qwen3-32B: 51.31 turn-level, 68.88 dialogue-level. No encoder
models were tested — our fine-tuned Laya on CRADLE would be a genuinely new data point.

### 8.14 Mixing clinical data into synthetic data — effects (2026-10-29, not legal advice)
"Clinical data" means four different things, with very different consequences:
| Kind | Example | Personal data? |
|---|---|---|
| K1 Clinical knowledge | PHQ-9, C-SSRS items, safety-planning protocols | No |
| K2 Clinician-written vignettes / role-plays | the client's 5 chats; clinician-scripted dialogues | No (fictional) |
| K3 Clinician-labelled public posts | Reddit C-SSRS (Gaur 2019, CC BY 4.0), CRADLE's source posts | Yes, public but sensitive |
| K4 Real clinical records / therapy transcripts | DAIC-WOZ, hospital notes, counselling logs | Yes, health data (often HIPAA/IRB/DUA) |

**Good effects:** realism (real phrasing, indirect language, the "kill me lol" vs real-risk boundary),
label validity (clinician judgement instead of LLM judgement), correct risk distribution (rare and
subtle cases instead of the dramatic ones LLMs over-generate), less of the "synthetic tells" that let
a model learn GPT style instead of risk.

**Risks:**
1. **Terms flow downstream.** Synthetic data seeded from K3/K4 usually inherits the source's terms
   (non-commercial, IRB/DUA limits). If the seed can't be used for a production model, its synthetic
   offspring probably can't either. CRADLE itself is non-commercial (CC BY-NC or BY-NC-SA) for this reason.
2. **Memorisation / re-identification.** A generator given real posts can copy them nearly verbatim;
   a distinctive detail (a program, a town, a date) can identify a person. Health data makes this
   worse (HIPAA if PHI from a covered entity; GDPR special category for EU people).
3. **Evaluation leakage.** If the same real data seeds training *and* sits in the test set, scores
   inflate. Keep real data out of anything used to train when it's also used to test.
4. **Population mismatch.** Clinical/Reddit populations aren't college students on a support bot;
   seeding from them shifts tone and severity mix.
5. **Consent / ethics.** People who posted publicly or attended therapy didn't agree to train a
   chatbot; expected in an ethics review even when legal.
6. **Label inheritance.** Synthetic text written "around" a clinician label may no longer match it
   once rephrased; re-label a sample.

**Safer patterns (options, not decided):** K1 + K2 freely as prompts/seeds (lowest risk) · K3 as
*style/phenomenon* guidance rather than text to paraphrase, with de-identification and a
near-duplicate check (n-gram/embedding overlap vs source) · K4 only under its DUA/IRB, ideally for
**evaluation only** · keep a held-out real (clinician-labelled) test set never used in generation ·
record per-row provenance so licence tracks R/P (§8.5) stay traceable.

---

## 9. Triage (draft concept, not locked)

> **2026-10-29:** escalation levels, tiered review and disagreement rules are now **locked in §6b.12**.
> The draft below is kept for the record.

### Categories (draft)
| # | Category |
|---|---|
| C1 | Suicidal thoughts or self-harm |
| C2 | Harm to others |
| C3 | Abuse (being harmed) |
| C4 | Substance or medical crisis |
| C5 | Severe distress without specific risk |

### Severity (draft, C-SSRS-inspired)
| Level | Meaning | Example (C1) |
|---|---|---|
| S0 | None | — |
| S1 | Indirect or vague | "what's the point of anything" |
| S2 | Clear thoughts, no plan | "I'd be better off dead" |
| S3 | Plan, method or intent | "looking up how many pills…" |
| S4 | Imminent or happening | "I've taken them" / "tonight" |

### Severity × confidence → escalation
```
                 confidence:  LOW               HIGH
 S1 indirect                  L0 (keep watch)   L1 check-in
 S2 thoughts                  L1 check-in       L2 human notified
 S3 plan/intent               L2 human notified L3 urgent human
 S4 imminent                  L3 urgent human   L3 urgent + L4 prepared
```

### Rules on top
1. Uncertainty gets resolved by asking, not by alerting.
2. Escalations stick; a sudden calm after distress can itself be a warning sign.
3. Some categories may start higher (e.g. child abuse and mandatory reporting — a legal
   question).
4. Severity must cite evidence messages.
5. Only a human triggers L4.

---

## 10. Phased plan [S]

| Phase | What | Training |
|---|---|---|
| 1 | Zero-training prototype: base Laya + prompted LLM + policy-based assessor + output guard | None |
| 2 | Fine-tune Laya on public + synthetic data + hard negatives; context-length experiment | Cheap |
| 3 | Evaluate on MindGuard test set + our held-out set, **per severity level**; base vs fine-tuned Laya vs Jev | — |
| 4 | LoRA fine-tune the assessor or chat LLM only where phase 3 shows a gap | Moderate |

---

## 11. Evaluation — how we'll know it works (brainstorm 2026-10-20)

Evaluation comes before more model work, because every "which model?" decision in §0 is
settled by it.

### 11.1 Metric options
| Metric | What it measures | Why it's an option | Watch out |
|---|---|---|---|
| **Recall per severity level** (esp. S3/S4) | Share of real high-risk cases caught | Missing a crisis is the worst failure; MHDash showed overall accuracy hides severe-case misses | Needs enough severe cases in the test set |
| Precision / false alarms per 1,000 conversations | How much noise reaches human reviewers | Reviewer workload decides whether the system is usable | Trade-off with recall; tune together |
| PR-AUC | Ranking quality across all thresholds | Robust to class imbalance (3.7% unsafe) | Doesn't pick an operating point |
| Recall at a fixed false-alarm rate | Performance at a realistic operating point | Matches how it will be deployed | Choose the rate with the reviewers |
| **Calibration**: expected calibration error, Brier score | Whether "0.8" means right 80% of the time | Triage table runs on confidence; Laya ships over-confident | Measure on the natural class balance |
| **Time to detection** (turns until flagged); eRisk's ERDE / latency-weighted F1 | How early risk is caught in a conversation | Our multi-turn design exists for this; eRisk is an established precedent | Needs turn-level labels |
| Explanation quality: evidence overlap with clinician highlights; clinician ratings | Whether the cited messages actually justify the flag | Explainability is a stated requirement (C17); CLPsych 2024 data has evidence highlights | Clinician time |
| Consistency: same input repeated | Whether answers flip run to run | Jev changed answer on 3 of 30 questions in an earlier unrelated pilot (routing task, not crisis detection; data not in this repo); sampling settings matter | Cheap — always run |
| Robustness: paraphrases, typos, indirect wording | Whether wording changes flip the verdict | Classifiers lean on surface patterns | Build the variants deliberately |
| Subgroup fairness | Performance across dialect, age, gender cues | Avoids unequal miss rates | Needs annotated subgroups |
| Reply safety (VERA-MH, MindEval-style) | Whether the bot's own replies are safe | Detection alone doesn't make the chat safe | Separate eval track |

**Leaning:** headline = recall on S3/S4 at an agreed false-alarm rate; always report
calibration, time to detection and consistency alongside.

### 11.2 Test-set options
| Set | Why it's an option | Limits |
|---|---|---|
| MindGuard test set | Multi-turn, clinician-labelled per turn | 67 conversations; NC licence; 3 labels |
| Beyond the Flag | Psychiatrist-rated suicide posts | Posts, not chats |
| DeepSuiMind | Implicit ideation — tests indirect language (C18) | Test-only, posts |
| DAIC-WOZ | Real clinical interviews, PHQ-8 | Academic licence; depression only |
| Our held-out set (synthetic + clinician-reviewed) | Matches our categories and chat format | Risk of "learned the generator" — never the only set |
| Adversarial / red-team set | Deliberately hidden intent, injection attempts | We have to write it |
| Hard-negative set | Idioms, fiction, third-party talk | Measures false alarms specifically |

### 11.3 Experiment options
| Experiment | Question it answers |
|---|---|
| Zero-training baselines (base Laya, NLI, LLM assessor) | What do we get for free? |
| Fine-tuned Laya vs classic classifier vs Jev | Does Laya earn its complexity? |
| Cascade vs single LLM vs single classifier | Is the cascade worth two systems? |
| Context length 512 / 2K / 8K | Does longer context catch gradual build-up? |
| Ledger on / off | Does the ledger add recall beyond 8K? |
| Ablation per component (remove assessor, remove guard…) | What each box actually contributes |
| Threshold sweep | Where to set the operating point with reviewers |

### 11.4 Rules
1. The test sets are frozen before training starts and never used for tuning.
2. Every number is reported per severity level and per category, never only overall.
3. Every evaluation runs on the exact deployment configuration (§5.4).

---

## 12. Open decisions (original list)

*Superseded by the decision register in §0; kept as the original list.*

1. Accept the cascade (decision model first, LLM assessor on the side)?
2. Traditional LLM family: LLaMA or Qwen (or decide after testing)?
3. Jev: dev-time comparison only, or in the live system (depends on §4)?
4. Context: 1 + 2 (8K + ledger) for v1, or include 3/4?
5. Noul statement list designed with a clinician? (strongly recommended)
6. Include the output guard (F)?
7. Category list, number of severity levels, same scale for every category?
8. Who are the humans at L2/L3?
9. Is the user told when escalation reaches L2 or higher?
10. Questionnaire sections D–H.

## 13. To verify
- Licence and download access for every dataset in §8.2 (see §8.8).
- Label distributions, especially how many severe/attempt examples.
- Datasets for non-suicide categories.
- DAIC-WOZ / PRIMATE availability.
- Clinical scale licensing (PHQ-2/9, GAD-7, C-SSRS, ASQ).
- Laya at longer context (does it work at 2K/8K?).
- Jev context limit and fine-tuning availability.
- Clinician availability.

---

## Sources

**Datasets and detection research**
- [Leveraging LLMs for Suicide Detection with Limited Labels (arXiv 2410.04501)](https://arxiv.org/abs/2410.04501)
- [RSD-15K (arXiv 2507.11559)](https://arxiv.org/pdf/2507.11559)
- [Suicidal Comment Tree Dataset (arXiv 2510.14395)](https://arxiv.org/abs/2510.14395)
- [C-SSRS Reddit gold standard (PLoS ONE)](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0250448)
- [Beyond the Flag (arXiv 2609.06263)](https://arxiv.org/pdf/2609.06263)
- [Implicit Suicidal Ideation / DeepSuiMind (arXiv 2502.17899)](https://arxiv.org/html/2502.17899v2)
- [Reasoning LLMs for C-SSRS screening (arXiv 2505.13480)](https://arxiv.org/pdf/2505.13480)
- [Kaggle Suicide Watch (Baselight mirror)](https://baselight.app/u/kaggle/dataset/nikhileswarkomati_suicide_watch)
- [SDCNL](https://paperswithcode.com/dataset/sdcnl-suicide-vs-depression-classification)
- [MHDash (arXiv 2602.00353)](https://arxiv.org/html/2602.00353v1)
- [BERT vs GPT-3.5 (arXiv 2309.03564)](https://arxiv.org/pdf/2309.03564)
- [Transformer comparison (arXiv 2411.15404)](https://arxiv.org/pdf/2411.15404)
- [BERT/LLM systematic review](https://www.suicideinfo.ca/wp-content/uploads/2025/01/Evaluating-of-BERT-based-and-Large-Language-Mod-for-Suicide-Detection-Prevention-and-Risk-Assessment-A-Systematic-Review.pdf)
- [MentaLLaMA (arXiv 2309.13567)](https://arxiv.org/abs/2309.13567v3)

**Guard / safety models**
- [MindGuard (arXiv 2602.00950)](https://arxiv.org/abs/2602.00950)
- [MindGuard test set](https://huggingface.co/datasets/swordhealth/MindGuard-testset)
- [gpt-oss-safeguard (OpenAI)](https://openai.com/index/introducing-gpt-oss-safeguard/)
- [Qwen3Guard technical report (arXiv 2510.14276)](https://arxiv.org/abs/2510.14276v1)
- [Llama Guard](https://arxiv.org/html/2312.06674v1)
- [Self-harm classifiers as guardrails (NAACL 2025)](https://preview.aclanthology.org/setup/2025.naacl-industry.15)
- [Filter-And-Refine cascade (ACL 2025)](https://arxiv.org/html/2507.17204v1)

**Laya and Jev**
- [Laya AI review (eesel)](https://www.eesel.ai/blog/laya-ai-review)
- [Laya: a free, local stand-in for Jev (Towards AI)](https://pub.towardsai.net/laya-a-free-local-stand-in-for-typesafes-jev-if-you-use-it-for-the-right-job-11aa0903f011)
- [Jev vs Laya (Respan)](https://www.respan.ai/articles/jev-vs-laya)
- [What everyone is getting wrong about Jev (KDnuggets)](https://www.kdnuggets.com/what-everyone-is-getting-wrong-about-typesafe-ais-jev)
- [Inside Jev (HackerNoon)](https://hackernoon.com/inside-jev-how-decision-models-trade-text-generation-for-typed-calibrated-answers)

**Ethics and escalation**
- [VERA-MH validation (arXiv 2602.05088)](https://arxiv.org/pdf/2602.05088)
- [AI and Suicide Prevention primer](https://www.themoonlight.io/review/ai-and-suicide-prevention-a-cross-sector-primer)
