"""Near-duplicate check: for each test-subset user turn, the highest TF-IDF cosine similarity to any
CRADLE train user turn. Compares positives (confirm turns) vs negatives."""
import sys, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

D = sys.argv[1]
te, tr = pd.read_parquet(f"{D}/test_subset.parquet"), pd.read_parquet(f"{D}/train.parquet")
vec = TfidfVectorizer(sublinear_tf=True, min_df=1).fit(pd.concat([tr.text, te.text]))
Xtr, Xte = vec.transform(tr.text), vec.transform(te.text)
best = np.zeros(len(te))
for i in range(0, len(te), 200):
    best[i:i + 200] = linear_kernel(Xte[i:i + 200], Xtr).max(axis=1)
te["max_sim"] = best
for name, g in (("positives", te[te["any"] == 1]), ("negatives", te[te["any"] == 0])):
    q = g.max_sim.quantile([0.5, 0.9, 0.99]).round(2).tolist()
    print(f"{name:9s} n={len(g):4d} median={q[0]} p90={q[1]} p99={q[2]} share>=0.8={np.mean(g.max_sim >= 0.8):.3f} share>=0.95={np.mean(g.max_sim >= 0.95):.3f}")
