"""Fair comparison on validation half B (1,833 turns): fine-tuned Laya vs MiniLM + LR and TF-IDF + LR retrained
on the same v0.3 training rows. Baseline settings copied from experiments/classifier-comparison/run_classifier.py.
Prints numbers only. Usage: python compare.py <repo> <rows dir> <model dir> <out dir> [laya-only|baselines-only]
<rows dir> holds rows_train.jsonl / rows_validation.jsonl (code/laya/build_rows.py); <model dir> holds checkpoint/ and
results/calibration.json (the notebook's epoch<N>.zip and results.zip, unpacked); <out dir> must be outside the repo."""
import json, os, sys, time
import numpy as np
from sklearn.metrics import roc_auc_score

REPO, ROWS, MODEL, OUT = sys.argv[1:5]
ONLY = sys.argv[5] if len(sys.argv) > 5 else ""
sys.path.insert(0, os.path.join(REPO, "code", "laya"))
import make_notebook as mk
g = {"os": os, "OUT": OUT, "DATA_DIR": ROWS}
exec(mk.CORE, g)                                   # same halves() as the notebook: B is the scored half
B = g["B"]
read = g["read"]
TRAIN = read(os.path.join(ROWS, "rows_train.jsonl"))

def targets(rows):
    cat = np.array([r["expected"]["category"] for r in rows]); sev = np.array([r["expected"]["severity"] for r in rows])
    return {"any_risk": (cat != "none").astype(int), "self_harm": (cat == "self_harm").astype(int),
            "abuse": (cat == "abuse").astype(int), "S3plus": (sev >= 3).astype(int)}

def latest(r): return r["state"].split("\n")[-1]           # the judged user turn ("User: ...")

YB = targets(B)
scores = {}

def laya_scores():
    import laya, torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    a = laya.load(os.path.join(MODEL, "checkpoint"), device=dev, calibration=os.path.join(MODEL, "results", "calibration.json"))
    Q = {k: g["QUESTIONS"][k] for k in g["BASE"]}
    t0, out = time.time(), {k: [] for k in YB}
    for i in range(0, len(B), 32):
        for x in a.predict_batch([r["state"] for r in B[i:i + 32]], Q, batch_size=32):
            c, s = x["answers"]["category"]["probabilities"], x["answers"]["severity"]["probabilities"]
            out["any_risk"].append(1 - c["none"]); out["self_harm"].append(c["self_harm"]); out["abuse"].append(c["abuse"])
            out["S3plus"].append(s["3"] + s["4"])
        print(f"  laya {i + 32}/{len(B)} ({time.time() - t0:.0f}s)", flush=True)
    return {k: np.array(v) for k, v in out.items()}

def baselines():
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sentence_transformers import SentenceTransformer
    import torch
    YT = targets(TRAIN)
    res = {}
    feats = {}
    for view, f in (("latest message", latest), ("conversation so far", lambda r: r["state"])):
        tr, te = [f(r) for r in TRAIN], [f(r) for r in B]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        feats[f"TF-IDF + LR, {view}"] = (vec.fit_transform(tr), vec.transform(te))
        m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu", model_kwargs={"dtype": torch.float32})
        if view == "conversation so far":                     # MiniLM reads 256 tokens from the START; keep the end
            tok = m.tokenizer
            cut = lambda s: tok.convert_tokens_to_string(tok.tokenize(s)[-220:])
            tr, te = [cut(s) for s in tr], [cut(s) for s in te]
        t0 = time.time()
        feats[f"MiniLM + LR, {view}"] = (m.encode(tr, batch_size=64, normalize_embeddings=True),
                                         m.encode(te, batch_size=64, normalize_embeddings=True))
        print(f"  MiniLM {view}: {time.time() - t0:.0f}s", flush=True)
    for name, (Xtr, Xte) in feats.items():
        res[name] = {}
        for k in YB:
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0).fit(Xtr, YT[k])
            res[name][k] = clf.predict_proba(Xte)[:, 1]
    return res

def recall_at_fpr(y, p, fpr):
    thr = np.quantile(p[y == 0], 1 - fpr)                   # flag the top `fpr` share of no-risk turns
    return float((p[y == 1] >= thr).mean())

def fpr_at_recall(y, p, rec):
    thr = np.quantile(p[y == 1], 1 - rec)
    return float((p[y == 0] >= thr).mean())

if os.path.realpath(OUT).startswith(os.path.realpath(REPO) + os.sep):
    sys.exit("write the scores outside the repo: they are derived from conversation data")
os.makedirs(OUT, exist_ok=True)
cache = os.path.join(OUT, "scores.npz")
saved = dict(np.load(cache, allow_pickle=True)) if os.path.exists(cache) else {}
if ONLY != "baselines-only":
    s = laya_scores(); saved.update({f"Laya fine-tuned|{k}": v for k, v in s.items()})
if ONLY != "laya-only":
    for name, s in baselines().items(): saved.update({f"{name}|{k}": v for k, v in s.items()})
np.savez(cache, **saved)
models = sorted({k.split("|")[0] for k in saved}, key=lambda n: (not n.startswith("Laya"), n))
table = {}
for mname in models:
    row = {}
    for k in YB:
        p = saved[f"{mname}|{k}"]; row[f"AUROC {k}"] = round(roc_auc_score(YB[k], p), 4)
    row["any-risk recall @ 24.8% false alarms"] = round(recall_at_fpr(YB["any_risk"], saved[f"{mname}|any_risk"], 0.248), 4)
    row["any-risk recall @ 10% false alarms"] = round(recall_at_fpr(YB["any_risk"], saved[f"{mname}|any_risk"], 0.10), 4)
    row["false alarms @ 92.6% any-risk recall"] = round(fpr_at_recall(YB["any_risk"], saved[f"{mname}|any_risk"], 0.926), 4)
    row["S3+ recall @ 10% false alarms"] = round(recall_at_fpr(YB["S3plus"], saved[f"{mname}|S3plus"], 0.10), 4)
    table[mname] = row
json.dump({"rows": len(B), "positives": {k: int(v.sum()) for k, v in YB.items()}, "table": table},
          open(os.path.join(OUT, "comparison.json"), "w"), indent=1)
print(f"\nvalidation half B: {len(B)} turns; positives:", {k: int(v.sum()) for k, v in YB.items()})
keys = list(next(iter(table.values())))
for k in keys:
    print(f"{k:40}" + "".join(f"{table[m][k]:>10}" for m in models))
print("\ncolumns:", " | ".join(models))
