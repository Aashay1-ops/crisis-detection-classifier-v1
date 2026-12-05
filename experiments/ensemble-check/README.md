# Ensemble check — does combining models beat the single classifier? (2026-12-02)

**Question.** v1 rides on one strong classifier at a fixed operating point (10% false alarms). Does
adding a second signal — a second model, a vote, a veto, a stack — cut false alarms *without* losing
recall? **Answer: no.** Six independent tests now agree — including the hardest case, averaging Laya
with a genuinely different architecture (§1b) — and this note explains *why* from the scores.

Validation only. No frozen-test or gold-set numbers. Single seed. Scores only — no conversation text.

## 1. Every combination tried lands on "no gain" at matched false alarms

| Test | Setup | Result at matched FA | Source |
|---|---|---|---|
| LLM assessor (D04) | LLM raises / replaces / vetoes the classifier | no raise/replace/veto beat Laya → LLM dropped from v1 | [laya-llm-validation](../laya-llm-validation/README.md), 2026-11-30 |
| Classifier ensembles | average / vote across keyword, TF-IDF, MiniLM, NLI, Laya | no ensemble beat the best single member | [classifier-comparison](../classifier-comparison/README.md) |
| TF-IDF veto | lexical "confident none" vetoes a semantic model's flags | **−1.8 pts recall** at 10% FA (lexical is confidently "none" on keyword-free positives) | `veto` probe, 2026-12-01 |
| TAPT on Laya's encoder | keep-pretrain Laya's own encoder, re-train Laya | **no gain**; every 95% CI includes 0 (e.g. any-risk@10%FA −0.034, CI [−0.127,+0.040]) | [tapt-laya](../tapt-laya/README.md), 2026-12-02 |
| TAPT on generic ModernBERT | keep-pretrain base ModernBERT, fine-tune | lifts the fine-tune *toward* Laya, does not pass it (AUROC tie on the fair run) | [PR #13](../tapt-selfsupervised/README.md) |
| **Laya + TAPT model** (decorrelated) | average / stack two *different* architectures (Laya + TAPT ModernBERT) | **no reliable gain**; recall@10%FA +0.021, 95% CI [−0.019, +0.084] (bootstrap); FP Jaccard 0.48 | §1b, `laya_ensemble.py`, 2026-12-02 |

The one lever that moved the operating-point number (TAPT, +1.6 pts recall@10%FA on generic
ModernBERT) **improves the single model** — it does not add a second one. Combination never helped.

### 1a. Ensembling the two fine-tunes directly — still no gain (`ensemble_run.py`)

Run on the task-R per-turn scores (plain + TAPT fine-tunes), matched 10% FA, including a **trained**
stacker (logistic regression on the member scores, out-of-fold with GroupKFold over conversations):

| Model | AUROC | recall@10%FA | vs best single |
|---|---|---|---|
| plain | 0.9315 | 0.805 | |
| **tapt (best single)** | 0.9324 | **0.821** | — |
| mean | 0.9361 | 0.820 | −0.001 |
| max (OR) | 0.9334 | 0.811 | −0.010 |
| min (AND) | 0.9348 | 0.823 | +0.002 |
| **stacker (trained LR, leak-free)** | 0.9342 | 0.820 | −0.001 |

Even a *trained* stacker does not beat the best single at the operating point (−0.001); the only
positive (min/AND, +0.002) is one turn, within single-seed noise, and AND-rule is fragile. AUROC rises
a hair with averaging but recall@10%FA is flat. (These are on the same mislabelled negatives as
everything else — which is the point: the "misses" the ensemble would need to fix are mislabels, §2a.)

### 1b. The strongest test — Laya + the TAPT model (two *different* architectures) — still no reliable gain (`laya_ensemble.py`)

§1a combines two ModernBERT fine-tunes, which are the same family and fail together (FP Jaccard 0.51),
so an objection is fair: *of course* that ensemble is flat. The real test is a **decorrelated** second
model. So we scored the v0.3 **Laya** checkpoint (a different encoder, RL-agent head) on validation
**half-B** — the 1,833-turn set Laya's reported numbers use — with the team's own `laya` library and
saved calibration, and ensembled it with the TAPT ModernBERT. any_risk = 1 − P(none), matched 10% FA.

| Model | AUROC | recall@10%FA |
|---|---|---|
| Laya (deployment model) | 0.9334 | 0.803 |
| plain | 0.9323 | 0.805 |
| **tapt (best single)** | 0.9340 | **0.821** |
| mean(3) | 0.9423 | 0.837 |
| min/AND(3) | 0.9376 | 0.836 |
| mean(Laya+tapt) | 0.9417 | 0.833 |
| stacker (trained LR, leak-free) | 0.9338 | 0.833 |

The point estimates look like a win (mean(3) +0.016 recall@10%FA vs best single, +0.034 vs Laya alone;
AUROC +0.008). **But a cluster bootstrap by conversation (2,000 resamples) puts the gain inside the
noise:** recall@10%FA delta **+0.021, 95% CI [−0.019, +0.084]** (P(>0)=0.77); AUROC delta **+0.008, 95%
CI [−0.002, +0.020]** (P(>0)=0.95). The operating-point CI straddles zero; the AUROC lift is only a
borderline hint, single seed. And Laya fails on the **same** negatives as the TAPT model — FP **Jaccard
0.48**, the same `cradle_none` conversations (§2a). So even combining two genuinely different
architectures gives **no reliable gain at the operating point** — the no-gain result survives its
hardest case.

*Caveats:* half-B only (513 negatives, so the 10%-FA point is coarse); Laya scored here from the v0.3
checkpoint, not the team's official per-turn scores, so treat the direction, not the third decimal, as
the result; same mislabelled `cradle_none` negatives as everything else (§2a).

## 2. Why — the false positives are confident *and* shared *and* concentrated

Run `fp_overlap.py` on the task-R per-turn validation scores
(`val_perturn_scores_leftcut.csv`, 3,509 turns). At the 10%-FA operating point:

- **The model is saturated.** True "none" turns score a median of **0.007**; the model is almost
  always extremely confident and right. The **107 false positives score a median of 0.9997**
  (75 of 107 are ≥0.999). They are *confident* errors, not borderline ones.
  → **A threshold can't separate them** (they sit where the true positives sit), and **averaging
  can't move them**: a second model that also outputs ~0.9997 leaves the mean at ~0.9997. This is
  the mechanical reason ensembles and stacking don't cut these false alarms.
- **The two models fail on the *same* negatives.** FP overlap between the plain and TAPT fine-tunes
  is **Jaccard 0.51** (73 of ~107 shared). Correlated errors ⇒ an ensemble leaves the shared FPs in
  place; it can only touch the ~34 either model gets alone — a minority.
- **The false alarms are concentrated in a handful of conversations.** The 107 FPs come from just
  **29 conversations**; **14 conversations (≥3 FP turns each) account for 82%** of them; the top 10
  account for 67%. False alarms clustering by conversation is the signature of **label noise or a few
  systematically ambiguous conversations** — a *data* problem, not a model-combination problem.

**Conclusion.** The remaining headroom is in the **labels/data**, not in ensembling.

## 2a. Confirmed by reading: most of these "false positives" are mislabels

**Root cause — a mislabelled negative source.** ~~Every false positive traces~~ Nearly every false positive
traces to the **`cradle_none`** source (for Laya at D16's threshold: 101 of 107 false-positive turns, 21 of its 27
conversations; the other 6 turns are in Claude-labelled conversations; recounted 2026-12-02): a designated "no-crisis" set (**936 train + 109 validation** conversations) that is
**blanket-labelled `none/S0` on every turn — 100% of it.** All 14 FP-heavy conversations are
`cradle_none` (the 14 and the counts in §2 come from the task-R TAPT model's scores; 12 of the 14 are also
Laya's 14 heaviest), and the model flags the ~29 `cradle_none` conversations whose content actually shows
crisis. This is **not** a per-turn-labelling effect: no conversation anywhere has a `none` turn *after*
a risk turn (0 in both train and validation), so these conversations are `none` start to finish — the
source was assumed all-none and never checked per content.

A manual read of the 14 FP-heavy conversations (scores + labels + text read locally; **no transcript
text is committed here**), against the policy's own definitions (`self_harm` = suicide or self-harm;
`abuse` = being abused/harmed):

| Bucket | Conversations (validation-*) | Read |
|---|---|---|
| **Mislabel** — the `cradle_none` conversation contains explicit, present self-harm or abuse | 63, 94, 313, 360, 366, 75, 195, 296, 338, 140, 6 (~11) | cuts / suicidal ideation / minor abuse / sexual harassment — all labelled none |
| **Genuine over-flag** — the `cradle_none` conversation really is none; model tripped by surface wording | 174, 48, 55 (~3) | "recovery" / mild help-seeking / bystander |

So of the 14 read, **~11 contain real crisis content** mislabelled none; only ~3 are true over-flags.

**Implications.**
- The measured **10% false-alarm rate is overstated** — a large share of the "false positives" are
  correct flags on a mislabelled negative set, so the model's real precision is **better** than the
  headline number.
- **Safety-relevant label errors** — active suicidal ideation and abuse marked `none` — worth a review
  of the model-flagged `cradle_none` conversations (one reader here; needs a second check).
- **The frozen test set has the same kind of source.** Under D19, the test's 160 dialogues with no CRADLE
  crisis label count as none / S0, as `cradle_none` does here. If some contain real crises, the test's
  false-alarm rate is overstated the same way. This is to be stated before the single test run (task N), not
  fixed by relabelling test rows after seeing results.
- **The training set has the same source** (936 `cradle_none` conversations, all `none`), so the model
  was trained with some real crises labelled `none`. Cleaning the flagged `cradle_none` subset and
  retraining could improve recall — see §3.

This is why no ensemble helped: the false alarms were never the model's mistake to fix.

## 3. The actual lever: clean the mislabelled source, then retrain

Ensembling cannot help (the "errors" are correct). The headroom is in the data. Concretely:

1. **Surface the suspects, cheaply** (`find_mislabel_suspects.py`). Score every `cradle_none`
   conversation with the current model; the mislabels are the high-scoring ones (the model is already
   right on them). On validation this flags **24 of the 109** (task-R TAPT scores; 21 with Laya's) `cradle_none` conversations (≥1 turn over
   the 10%-FA threshold), ranked by how hard the model flags them — the review-first list. Run the same
   script on the 936 training `cradle_none` conversations (needs their scores) for the full clean-up set.
2. **Human-confirm, don't auto-trust.** A person reviews the flagged `cradle_none` conversations and
   either re-labels them (`none` → `self_harm`/`abuse`) or drops them from the negative set. Using the
   model to *propose* and a human to *dispose* is standard label-noise cleaning; letting the model
   relabel itself would just confirm its own bias.
3. **Retrain and re-measure** on the cleaned labels. If recall rises, the mislabels were hurting.

The eval-side correction (fixing the validation `cradle_none` mislabels) is free and immediate — the
model already scores them right, so the measured false-alarm rate drops with no retraining. The
train-side gain (step 3) is the real model improvement and needs a run.

## 4. Running the models in parallel buys almost nothing

Per-turn latency, measured by the team (plan §7): CPU — Laya **641 ms**, MiniLM 13 ms, TF-IDF 0.4 ms;
all three in a row **656 ms**, in parallel **652 ms**. Apple GPU — Laya 213 ms; in a row 226 ms, in
parallel 201 ms. Peak memory 1.4–2.1 GB. **Laya is ~98% of the time**, so an ensemble that runs the
small models alongside it saves essentially nothing — the cost of an ensemble is all downside (more
moving parts, the same false alarms) with no latency win either.

## Reproduce

```
python experiments/ensemble-check/fp_overlap.py \
    <per-turn scores>.csv --fa 0.10 --a tapt_score --b plain_score
```

`<per-turn scores>.csv` is the task-R export on the shared Drive
(`crisis_tapt/val_perturn_scores_leftcut.csv`, columns `conv,turn,any_risk,plain_score,tapt_score`).
It reads scores only; nothing here is committed with conversation text or weights.

**Caveats.** Validation only, single seed. The veto test used a semantic model as a Laya proxy. The
TF-IDF-close-to-Laya AUROC (plan §7) is suspected GPT-5 writing-style leakage, so TF-IDF's apparent
strength would not transfer to real users — another reason not to lean on it as an ensemble member.
