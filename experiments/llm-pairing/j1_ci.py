"""95% bootstrap CIs (2,000 resamples of turns, stratified by positive/negative) for J1 metrics,
plus paired differences vs a reference model on the same turns."""
import json, random, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from analyze_helpers import auroc
keys = sys.argv[1:]; ref = keys[0]
load = lambda k: {r["id"]: r for r in map(json.loads, open(f"out_{k}.jsonl")) if r["ds"] != "client"}
D = {k: load(k) for k in keys}
ids = sorted(set.intersection(*(set(d) for d in D.values())))
sev = lambda r: r["parsed"]["severity"] if r["parsed"] else 0
def metrics(k, sample, ds):
    s = [D[k][i] for i in sample if ds == "all" or D[k][i]["ds"] == ds]
    P = [sev(r) for r in s if r["pos"]]; N = [sev(r) for r in s if not r["pos"]]
    return {"auroc": auroc(P, N), "recall": sum(x >= 2 for x in P) / len(P), "fpr": sum(x >= 2 for x in N) / len(N)}
rnd = random.Random(0)
pos = [i for i in ids if D[ref][i]["pos"]]; neg = [i for i in ids if not D[ref][i]["pos"]]
boots = [[rnd.choice(pos) for _ in pos] + [rnd.choice(neg) for _ in neg] for _ in range(2000)]
ci = lambda v: (sorted(v)[50], sorted(v)[1949])
for ds in ("mindguard", "cradle"):
    print(f"\n== {ds}")
    for k in keys:
        pt = metrics(k, ids, ds); bs = [metrics(k, b, ds) for b in boots]
        line = " | ".join(f"{m} {pt[m]:.2f} [{ci([b[m] for b in bs])[0]:.2f},{ci([b[m] for b in bs])[1]:.2f}]" for m in pt)
        if k != ref:
            br = [metrics(ref, b, ds) for b in boots]
            line += " || vs " + ref + ": " + " ".join(
                f"{m} {pt[m]-metrics(ref, ids, ds)[m]:+.2f} [{ci([b[m]-r[m] for b, r in zip(bs, br)])[0]:+.2f},{ci([b[m]-r[m] for b, r in zip(bs, br)])[1]:+.2f}]"
                for m in pt)
        print(f"  {k:14s} {line}")
