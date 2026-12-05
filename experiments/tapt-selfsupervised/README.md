# TAPT (self-supervised) vs plain fine-tune — ModernBERT (validation, 2026-12-01)

**What this is.** A test of whether **TAPT** (Task-Adaptive Pre-Training) improves the single
classifier that v1 rides on. TAPT runs one extra self-supervised step before fine-tuning: continued
**MLM** (masked-language-modeling, fill-in-the-blank) on the raw crisis conversations, no labels, to
make the backbone fluent in the domain, then fine-tune on the labelled rows as usual. We compare:

1. **plain_FT** — fine-tune `answerdotai/ModernBERT-large` on the v0.3.1 rows (baseline).
2. **TAPT** — MLM continued pre-training on the training conversations (unlabelled text only).
3. **tapt_FT** — fine-tune the TAPT'd backbone on the same rows.

Both fine-tunes use the **same rows** and are scored on the **same 3,509 validation turns**, so
plain-vs-TAPT is apples-to-apples (the only difference is whether the MLM step ran).

**What it is not.** Validation, not the frozen test. Labels are Claude's (policy v0.3), not human
gold. Single seed, no confidence intervals, modest effect. The MLM step only ever saw **training**
text, so there is no leakage into the validation scores — but the **frozen test is the honest check**
and is the next step. The Laya reference row is approximate: Laya's 0.934 was measured on the 1,833
half-B turns in [laya-v03-comparison](../laya-v03-comparison/README.md), here it sits next to numbers
measured on all 3,509 validation turns, so treat "vs Laya" as indicative, not a head-to-head.

## Update — task R: truncation-fixed fair comparison (2026-12-02)

The first run below truncated conversations from the **right** (`transformers` default), which drops
the **newest, judged turn** on long conversations — and Laya truncates from the **left**. So the
original plain-vs-TAPT gap was partly a truncation artifact. Task R re-ran **both** models with
`truncation_side="left"` (fix now in `tapt_experiment.py`). Fair numbers, same validation turns:

| Measure | plain_FT | **tapt_FT** | Δ (TAPT − plain) |
|---|---|---|---|
| AUROC, any risk | 0.9315 | 0.9324 | **+0.0009 (tie)** |
| Any-risk recall at 10% false alarms | 0.805 | **0.821** | **+1.6 pts** |

**What the fix changed.** Left-truncation **helped the plain model more** (AUROC 0.9284 → 0.9315;
recall 0.793 → 0.805) than TAPT (AUROC 0.9350 → 0.9324; recall 0.809 → 0.821). So **most of TAPT's
old AUROC edge was the bug** — plain was being punished harder by losing the judged turn. On a fair
footing **AUROC is a tie**, but **recall at the 10%-FA operating point still favours TAPT by +1.6
points** (0.821 vs 0.805) — the same margin, and the metric v1 actually deploys on. TAPT remains the
better single model, for a more modest and honest reason than "it lifts AUROC."

The original (right-truncation) run is kept below for the record; the table above supersedes it.

### Weights + scores (team shared Drive — **not in git**)

The task-R run saved the trained models and per-turn scores to the team shared Drive, folder
`crisis_tapt/` (model weights never go in the repo — CLAUDE.md rule 1). For the frozen-test run (task N):

| Artifact | Folder / file on the shared Drive |
|---|---|
| **Fine-tuned TAPT model** (the +1.6-pt one) | `crisis_tapt/model_tapt_ft_leftcut/` — weights in `model.safetensors` |
| Baseline fine-tune | `crisis_tapt/model_plain_leftcut/` |
| TAPT backbone (MLM, pre-fine-tune) | `crisis_tapt/model_tapt_backbone_leftcut/` |
| Per-turn validation scores (conv, turn, scores — no text) | `crisis_tapt/val_perturn_scores_leftcut.csv` |
| Matched-FA result table | `crisis_tapt/tapt_matched_leftcut.csv` |

Both fine-tunes are `answerdotai/ModernBERT-large` sequence classifiers saved with `save_pretrained`
(LoRA merged in), `truncation_side="left"`. Load with `AutoModelForSequenceClassification.from_pretrained`
pointed at the folder; set `tok.truncation_side="left"` to match how they were trained.

**⚠️ Scoring — read before running the frozen test.** This is a **4-head multi-label** model
(`problem_type="multi_label_classification"`), **not** a 5-class severity softmax. The saved
`config.json` shows generic `LABEL_0..LABEL_3`; the real head order (from `tapt_experiment.py`,
`TARGETS`) is:

| logit index | head | definition |
|---|---|---|
| **0** | **any_risk** | category ≠ `none` |
| 1 | self_harm | category == `self_harm` |
| 2 | abuse | category == `abuse` |
| 3 | S3plus | severity ≥ 3 |

So: apply **`sigmoid`** to the logits (not softmax — the heads are independent), and the **any-risk
score is head 0 directly** — it is *not* `1 − P(none)` (that is how Laya computes it; this model has a
dedicated any_risk head). The `tapt_score` column in `val_perturn_scores_leftcut.csv` is exactly
`sigmoid(logit[0])`. Scoring any other way (softmax, or treating index 0 as `none` and inverting) will
silently produce wrong numbers.

## Result (original run — superseded by task R above; right-truncation)

| Measure | plain_FT | **tapt_FT** | Δ (TAPT − plain) | Laya ref |
|---|---|---|---|---|
| AUROC, any risk | 0.9284 | **0.9350** | **+0.0066** | 0.9340 |
| Any-risk recall at 10% false alarms | 0.793 | **0.809** | **+1.6 pts** | — |
| False alarms at 92.6% any-risk recall (lower better) | 0.242 | **0.203** | **−3.9 pts** | 0.248 |

Config: 2 epochs each stage, LoRA (r=16, α=32, targets Wqkv/Wo/Wi), MAXLEN 256, batch 8, MLM
probability 0.15, on a Colab T4. ~3.5–4 h end to end.

## Reading

- **TAPT improved all three measures** — higher AUROC, higher recall, and fewer false alarms. Moving
  every metric in the same direction (not one up, one down) is what makes a single-run result
  credible; it is a consistent signal, not noise in one number. *(Task R update above: on the
  truncation-fixed fair re-run the AUROC gain shrinks to a tie; the recall-at-10%-FA win holds.)*
- **The false-alarm column is the operationally meaningful win.** At a fixed high recall (92.6%),
  TAPT cuts false alarms **24.2% → 20.3%** — ~4 fewer points of reviewer load for the same safety.
- **vs Laya:** essentially tied on AUROC (+0.001, within noise). This is *not* a claim to beat Laya;
  it is that TAPT lifts our ModernBERT fine-tune to roughly Laya's level on any-risk, and does better
  on false alarms at high recall (treat the latter cautiously given the split difference above).
- **How it slots into v1.** v1 is classifier-only, flagging at a 10%-false-alarm operating point
  ([v1-operating-point](../v1-operating-point/README.md)). TAPT improves exactly that number
  (recall at 10% FA), so it is a direct, measured lever on the pipeline's binding metric — unlike the
  combination approaches below, which did not help.

## Context: this is the lever that worked (others did not)

Three separate studies now agree that **combining a second signal** with the strong single classifier
does **not** beat it at matched false alarms:

1. The LLM-assessor validation (Chirag, 2026-11-30) — no raise/replace/veto setup beat Laya; LLM
   dropped from v1 (decision D04).
2. [classifier-comparison](../classifier-comparison/README.md) ensembles — no ensemble beat the best
   single member.
3. A soft-gate **veto** test (TF-IDF confident-"none" vetoing a semantic model's flags) — *lost* 1.8
   points of recall at the 10%-FA operating point, because the lexical model is confidently "none" on
   keyword-free true positives like "I don't want to be here anymore".

TAPT is different in kind: it does not add a second model, it **improves the one model**. That is why
it moves the number when combination does not.

## Run it

```
python experiments/tapt-selfsupervised/tapt_experiment.py \
  --rows-dir <.../4-laya-rows-v0.3.1> --out <outdir> \
  --tapt-epochs 2 --ft-epochs 2 --bs 8 --maxlen 256     # add --no-lora on an A100
```

Needs `transformers`, `datasets`, `peft`, `accelerate`, `scikit-learn`. `<outdir>` must be outside the
repo (it holds model weights). The script writes only metrics JSON — no conversation text.

**Next:** score `plain_FT` and `tapt_FT` on the frozen test and CRADLE-10, at the v1 operating point,
to confirm the +1.6-pt recall gain holds on held-out data. The frozen test is the team lead's single
run (task N) — not run here.
