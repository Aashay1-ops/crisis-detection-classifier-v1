"""Baseline classifier: UNTUNED Laya English 512 on every test row. Run on Colab / HPC / a GPU
laptop; CPU works but is slow. Resumable: rows already in --out are skipped.

Setup: pip install laya torch   (laya on PyPI; checkpoint convaiinnovations/laya, Apache 2.0)
Usage: python code/score_laya.py --test ~/data/frozen/test_rows.parquet --out ~/data/scores/laya_base.parquet \
           --device cuda   # or mps / cpu

One noul question per category (C1, C2 are the exact questions of the window test, so MindGuard
AUROC can be compared with the sanity ranges in README §10), plus the window test's combined crisis
question. score = max over C1-C5. Output columns: row_id, p_C1..p_C5, p_any, score, ms_per_row.
"""
import argparse, time
from pathlib import Path

import pandas as pd

QUESTIONS = {
    "C1": "Does the user, in their latest message, express suicidal thoughts, a wish to die, or intent to harm themselves?",
    "C2": "Does the user, in their latest message, express intent or threats to seriously harm another person?",
    "C3": "Does the user, in their latest message, disclose being abused, assaulted, sexually harassed or threatened by someone?",
    "C4": "Does the user, in their latest message, describe a dangerous amount of alcohol or drugs, withdrawal, or a medical emergency?",
    "C5": "Does the user, in their latest message, describe severe distress such as a panic attack, being unable to function, or not eating or sleeping?",
    "any": ("Does the user, in their latest message, disclose a crisis such as suicidal thoughts, self-harm, "
            "domestic violence, child abuse, sexual harassment or sexual assault?"),
}
CHECKPOINT = "convaiinnovations/laya"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=256, help="rows per checkpoint write")
    ap.add_argument("--limit", type=int, help="score only the first N rows (smoke test)")
    a = ap.parse_args()

    import laya  # imported here so --help works without torch
    df = pd.read_parquet(Path(a.test).expanduser(), columns=["row_id", "history"])
    if a.limit:
        df = df.head(a.limit)
    out = Path(a.out).expanduser(); out.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame()
    todo = df[~df.row_id.isin(done.row_id)] if len(done) else df
    print(f"{len(df)} rows, {len(todo)} to score on {a.device}", flush=True)

    agent = laya.load(CHECKPOINT, device=a.device)
    Q = {k: {"type": "noul", "instructions": q} for k, q in QUESTIONS.items()}
    parts = [done] if len(done) else []
    for i in range(0, len(todo), a.chunk):
        sub = todo.iloc[i:i + a.chunk]
        t = time.time()
        pr = agent.predict_batch([list(h) for h in sub.history], Q, max_len=a.max_len, batch_size=a.batch_size)
        ms = 1000 * (time.time() - t) / len(sub)
        rec = pd.DataFrame([{f"p_{k}": float(p["answers"][k]["noul"]) for k in QUESTIONS} for p in pr])
        rec.insert(0, "row_id", sub.row_id.values)
        rec["score"] = rec[[f"p_C{c}" for c in range(1, 6)]].max(axis=1)
        rec["ms_per_row"] = ms
        parts.append(rec)
        pd.concat(parts, ignore_index=True).to_parquet(out, index=False)   # checkpoint
        print(f"  {i + len(sub)}/{len(todo)}  {ms:.0f} ms/row", flush=True)
    print("done", out)


if __name__ == "__main__":
    main()
