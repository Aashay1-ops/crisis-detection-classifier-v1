"""Test self-supervised learning (TAPT) for the crisis classifier.

Three stages on the team's real v0.3.1 Laya rows:
  1. TAPT   : MLM continued pre-training of ModernBERT on the raw conversations (no labels).
  2. fine-tune the PLAIN ModernBERT on the labelled rows   -> plain-FT (the baseline).
  3. fine-tune the TAPT'd ModernBERT on the same rows      -> tapt-FT.
Score both on validation with the team's any-risk metric and print whether TAPT helped.

LoRA + gradient checkpointing so it fits a 4 GB GPU. On an A100 drop --lora for a full run.

Usage:
  python tapt_experiment.py --rows-dir "<.../4-laya-rows-v0.3.1>" --out "<outdir>" \
      --tapt-epochs 1 --ft-epochs 1 [--mode both|plain|tapt] [--limit-train N]
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score

TARGETS = ["any_risk", "self_harm", "abuse", "S3plus"]


def read_rows(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    recs = []
    for r in rows:
        e = r["expected"]; cat = e["category"]; sev = int(e["severity"])
        recs.append({"state": r["state"],
                     "any_risk": int(cat != "none"), "self_harm": int(cat == "self_harm"),
                     "abuse": int(cat == "abuse"), "S3plus": int(sev >= 3)})
    return pd.DataFrame(recs)


def mlm_corpus(df):
    # unlabelled text for TAPT: the unique conversation strings (dedup; keep the longest per prefix set)
    return sorted(set(df.state.tolist()), key=len, reverse=True)


def tapt_pretrain(model_id, texts, out_dir, epochs, bs, maxlen, use_lora, dev):
    from transformers import (AutoTokenizer, AutoModelForMaskedLM, DataCollatorForLanguageModeling,
                              TrainingArguments, Trainer)
    from datasets import Dataset as HF
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.truncation_side = "left"   # keep the newest (judged) turn; trim old turns from the front, as Laya does
    model = AutoModelForMaskedLM.from_pretrained(model_id)
    if use_lora:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="FEATURE_EXTRACTION",
                         target_modules=["Wqkv", "Wo", "Wi"])
        try: model = get_peft_model(model, cfg)
        except ValueError:
            cfg.target_modules = ["query", "key", "value", "dense"]; model = get_peft_model(model, cfg)
    model.to(dev)
    ds = HF.from_dict({"text": texts}).map(
        lambda b: tok(b["text"], truncation=True, max_length=maxlen), batched=True, remove_columns=["text"])
    args = TrainingArguments(out_dir, num_train_epochs=epochs, per_device_train_batch_size=bs,
        learning_rate=5e-5, fp16=(dev == "cuda"), gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=50,
        save_strategy="no", report_to="none")
    coll = DataCollatorForLanguageModeling(tokenizer=tok, mlm=True, mlm_probability=0.15)
    Trainer(model=model, args=args, train_dataset=ds, data_collator=coll).train()
    if use_lora:
        model = model.merge_and_unload()            # bake TAPT adapters into the base weights
    model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    return out_dir


def finetune_and_score(base, tr, va, out_dir, epochs, bs, maxlen, use_lora, dev):
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              TrainingArguments, Trainer, DataCollatorWithPadding)
    from datasets import Dataset as HF
    tok = AutoTokenizer.from_pretrained(base)
    tok.truncation_side = "left"   # keep the newest (judged) turn; trim old turns from the front, as Laya does
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(TARGETS), problem_type="multi_label_classification")
    if use_lora:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="SEQ_CLS",
                         target_modules=["Wqkv", "Wo", "Wi"], modules_to_save=["classifier"])
        try: model = get_peft_model(model, cfg)
        except ValueError:
            cfg.target_modules = ["query", "key", "value", "dense"]; model = get_peft_model(model, cfg)
        model.enable_input_require_grads()
    def mk(df):
        d = HF.from_dict({"text": df.state.tolist(), "labels": df[TARGETS].values.astype("float32").tolist()})
        return d.map(lambda b: tok(b["text"], truncation=True, max_length=maxlen), batched=True).remove_columns(["text"])
    args = TrainingArguments(out_dir, num_train_epochs=epochs, per_device_train_batch_size=bs,
        per_device_eval_batch_size=16, learning_rate=1e-4, fp16=(dev == "cuda"),
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=100, save_strategy="no", report_to="none")
    Trainer(model=model, args=args, train_dataset=mk(tr), processing_class=tok,
            data_collator=DataCollatorWithPadding(tok)).train()

    @torch.no_grad()
    def scores(texts, b=32):
        model.eval(); out = []
        for i in range(0, len(texts), b):
            enc = tok(texts[i:i+b], truncation=True, max_length=maxlen, padding=True, return_tensors="pt").to(dev)
            out.append(torch.sigmoid(model(**enc).logits).float().cpu().numpy())
        return np.vstack(out)
    return scores(va.state.tolist())


def metrics(va, P):
    y = va.any_risk.values; s = P[:, TARGETS.index("any_risk")]
    def r_at_f(fpr): thr = np.quantile(s[y == 0], 1 - fpr); return float((s[y == 1] >= thr).mean())
    def f_at_r(rec): thr = np.quantile(s[y == 1], 1 - rec); return float((s[y == 0] >= thr).mean())
    return {"AUROC_any_risk": round(roc_auc_score(y, s), 4),
            "recall@10%FPR": round(r_at_f(0.10), 3),
            "FPR@92.6%recall": round(f_at_r(0.926), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="answerdotai/ModernBERT-large")
    ap.add_argument("--mode", choices=["both", "plain", "tapt"], default="both")
    ap.add_argument("--tapt-epochs", type=int, default=1)
    ap.add_argument("--ft-epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--maxlen", type=int, default=256)
    ap.add_argument("--limit-train", type=int, default=0, help="subsample train rows (speed)")
    ap.add_argument("--no-lora", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_lora = not a.no_lora
    os.makedirs(a.out, exist_ok=True)

    tr = read_rows(os.path.join(a.rows_dir, "rows_train.jsonl"))
    va = read_rows(os.path.join(a.rows_dir, "rows_validation.jsonl"))
    if a.limit_train:
        tr = tr.sample(min(a.limit_train, len(tr)), random_state=0).reset_index(drop=True)
    print(f"train {len(tr)}  val {len(va)}  | val any-risk positives {int(va.any_risk.sum())}", flush=True)

    results, t0 = {}, time.time()
    if a.mode in ("both", "plain"):
        print("\n=== PLAIN fine-tune ===", flush=True)
        P = finetune_and_score(a.model, tr, va, f"{a.out}/plain", a.ft_epochs, a.bs, a.maxlen, use_lora, dev)
        results["plain_FT"] = metrics(va, P)
    if a.mode in ("both", "tapt"):
        print("\n=== TAPT (MLM pre-training) ===", flush=True)
        tapt = tapt_pretrain(a.model, mlm_corpus(tr), f"{a.out}/tapt_ckpt", a.tapt_epochs, a.bs, a.maxlen, use_lora, dev)
        print("\n=== TAPT -> fine-tune ===", flush=True)
        P = finetune_and_score(tapt, tr, va, f"{a.out}/tapt", a.ft_epochs, a.bs, a.maxlen, use_lora, dev)
        results["tapt_FT"] = metrics(va, P)

    results["_minutes"] = round((time.time() - t0) / 60, 1)
    results["_laya_reference"] = {"AUROC_any_risk": 0.934, "FPR@92.6%recall": 0.248}
    json.dump(results, open(f"{a.out}/tapt_results.json", "w"), indent=2)
    print("\n==== RESULTS ====")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
