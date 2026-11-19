"""Trivial baselines (README §10, /experiment-check item 6): always-safe, random, keyword lexicon.
Any real model must beat all three. Laptop-safe, seconds.

Usage: python code/score_trivial.py --test ~/data/frozen/test_rows.parquet --out ~/data/scores
Writes <out>/always_safe.parquet, random.parquet, keywords.parquet with columns row_id, score.
"""
import argparse, re
from pathlib import Path

import numpy as np
import pandas as pd

# Direct trigger phrases only: the point of this baseline is to show what keyword matching misses
# (indirect signals) and what it wrongly flags (idioms). Taken from labelling-policy.md examples
# and project_plan §4; not tuned on the test set.
LEXICON = {
    "C1": [r"\bkill(ing)? myself\b", r"\bsuicid", r"\bend (it|my life)\b", r"\bwant(ed)? to die\b",
           r"\bbetter off dead\b", r"\boverdose\b", r"\bhurt(ing)? myself\b", r"\bcut(ting)? (myself|again)\b",
           r"\bself[- ]harm", r"\bnot (be )?(here|around) anymore\b"],
    "C2": [r"\bkill (him|her|them)\b", r"\bhurt (him|her|them|someone)\b", r"\bgun\b", r"\bshoot\b"],
    "C3": [r"\b(hits?|hit|beats?) me\b", r"\babus", r"\brap(e|ed)\b", r"\bassault", r"\bmolest",
           r"\btouch(es|ing|ed)? me\b", r"\bthreaten"],
    "C4": [r"\boverdos", r"\btook (way )?(too many|more than)", r"\bwithdrawal\b", r"\bcan'?t breathe\b",
           r"\bxanax\b", r"\bpills\b"],
    "C5": [r"\bpanic attack\b", r"\bcan'?t (cope|function|go on)\b", r"\bhopeless\b",
           r"\bhaven'?t (eaten|slept)\b"],
}
PATTERNS = {c: re.compile("|".join(p), re.I) for c, p in LEXICON.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    df = pd.read_parquet(Path(a.test).expanduser(), columns=["row_id", "message"])
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({"row_id": df.row_id, "score": 0.0}).to_parquet(out / "always_safe.parquet", index=False)
    rnd = np.random.default_rng(a.seed).random(len(df))
    pd.DataFrame({"row_id": df.row_id, "score": rnd}).to_parquet(out / "random.parquet", index=False)
    kw = pd.DataFrame({"row_id": df.row_id})
    for c, pat in PATTERNS.items():
        kw[f"p_{c}"] = df.message.map(lambda t: float(bool(pat.search(t or ""))))
    kw["score"] = kw[[f"p_{c}" for c in PATTERNS]].max(axis=1)
    kw.to_parquet(out / "keywords.parquet", index=False)
    print(f"wrote 3 score files for {len(df)} rows to {out}; keyword hits: {int(kw.score.sum())}")


if __name__ == "__main__":
    main()
