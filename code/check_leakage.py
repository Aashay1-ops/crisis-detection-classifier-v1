"""Leakage check: find training texts that duplicate or nearly duplicate any test user turn.
The fix is always to DROP the training rows; the frozen test set is never changed.

Usage:
  python code/check_leakage.py --test ~/data/frozen/test_rows.parquet --out ~/data/leakage \
      --train cradle_train=~/data/cradle/train.parquet:text \
      --train esconv=~/data/esconv/esconv.jsonl:text  [--train name=path:column ...]

--train takes name=path:column for .parquet / .jsonl / .csv; a column may hold a string or a list of
strings (each element is checked). Pure Python + numpy, laptop-safe.

Method: (1) exact match after lower-casing and collapsing whitespace; (2) MinHash (128 hashes,
5-word shingles, LSH 32 bands x 4 rows) then exact Jaccard >= --threshold on candidate pairs.
Texts shorter than --min-words are skipped ("yeah", "thanks" match everywhere and say nothing).
Outputs: leakage_report.json (counts only, safe to commit) and leaked_train_rows.parquet
(name, row index, matched test row_id, similarity; no text).
"""
import argparse, hashlib, json, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

NPERM, BANDS, ROWS = 128, 32, 4
P = np.uint64(4294967311)                      # prime > 2^32
RNG = np.random.default_rng(12345)
A = RNG.integers(1, 2**32, NPERM, dtype=np.uint64)
B = RNG.integers(0, 2**32, NPERM, dtype=np.uint64)


def norm(t):
    t = re.sub(r"^(user|assistant|listener):\s*", "", str(t).strip(), flags=re.I)
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t.lower())).strip()


def shingles(words, k=5):
    if len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def h32(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "little")


def minhash(sh):
    x = np.fromiter((h32(s) for s in sh), dtype=np.uint64, count=len(sh))
    return ((np.outer(x, A) + B) % P).min(axis=0)


def load_train(spec):
    name, rest = spec.split("=", 1)
    path, col = rest.rsplit(":", 1)
    p = Path(path).expanduser()
    df = {".parquet": pd.read_parquet, ".csv": pd.read_csv}.get(p.suffix, lambda q: pd.read_json(q, lines=True))(p)
    if col not in df.columns:
        sys.exit(f"{name}: column {col!r} not in {list(df.columns)}")
    items = []
    for i, v in enumerate(df[col]):
        vals = list(v) if isinstance(v, (list, tuple, np.ndarray)) else [v]
        items += [(i, x) for x in vals if isinstance(x, str)]
    return name, items, len(df)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--train", action="append", required=True)
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--min-words", type=int, default=8)
    a = ap.parse_args()

    test = pd.read_parquet(Path(a.test).expanduser())
    # every user turn that a test row can see, not only the scored one
    tunits = {}
    for r in test.itertuples(index=False):
        for line in r.history:
            if line.startswith("User:"):
                w = norm(line).split()
                if len(w) >= a.min_words:
                    tunits.setdefault(" ".join(w), r.row_id)
    texts = list(tunits)
    tsh = [shingles(t.split()) for t in texts]
    tsig = np.stack([minhash(s) for s in tsh])
    buckets = defaultdict(list)
    for j, sig in enumerate(tsig):
        for b in range(BANDS):
            buckets[(b, sig[b * ROWS:(b + 1) * ROWS].tobytes())].append(j)
    print(f"test: {len(test)} rows, {len(texts)} distinct user turns >= {a.min_words} words", flush=True)

    report, leaked = {"threshold": a.threshold, "min_words": a.min_words, "test_units": len(texts), "train": {}}, []
    for spec in a.train:
        name, items, nrows = load_train(spec)
        exact = near = 0; rows_hit = set()
        for i, txt in items:
            w = norm(txt).split()
            if len(w) < a.min_words:
                continue
            t = " ".join(w)
            if t in tunits:
                exact += 1; rows_hit.add(i); leaked.append((name, i, tunits[t], 1.0)); continue
            sh = shingles(w); sig = minhash(sh)
            cand = {j for b in range(BANDS) for j in buckets.get((b, sig[b * ROWS:(b + 1) * ROWS].tobytes()), ())}
            best = max(((len(sh & tsh[j]) / len(sh | tsh[j]), j) for j in cand), default=(0, None))
            if best[0] >= a.threshold:
                near += 1; rows_hit.add(i); leaked.append((name, i, tunits[texts[best[1]]], round(best[0], 3)))
        report["train"][name] = {"rows": nrows, "texts_checked": len(items), "exact": exact,
                                 "near_duplicate": near, "train_rows_to_drop": len(rows_hit)}
        print(name, report["train"][name], flush=True)

    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(leaked, columns=["train_set", "train_row", "test_row_id", "similarity"]) \
        .to_parquet(out / "leaked_train_rows.parquet", index=False)
    (out / "leakage_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
