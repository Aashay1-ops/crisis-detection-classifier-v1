import json, sys, random
R = json.load(open(sys.argv[1]))
speed = [r for r in R if "ms_per_turn" in r]
T = [r for r in R if "labels" in r]
C = ["td1024", "td512", "tdcur", "en512"]

def auroc(pos, neg):
    if not pos or not neg: return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank, i, s = {}, 0, 0.0
    ranks = [0.0] * len(allv)
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]: j += 1
        for k in range(i, j): ranks[k] = (i + j + 1) / 2
        i = j
    rp = sum(r for r, (_, y) in zip(ranks, allv) if y)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

def fpr_at_tpr(pos, neg, tpr=0.9):
    th = sorted(pos, reverse=True)[max(0, int(len(pos) * tpr + 0.999) - 1)]
    return sum(v >= th for v in neg) / len(neg)

def split(rows, c, q, lab):
    return [r[c][q] for r in rows if r["labels"][lab]], [r[c][q] for r in rows if not r["labels"][lab]]

def boot_diff(rows, q, lab, a="td1024", b="td512", n=1000):
    convs = sorted({r["conv"] for r in rows}); by = {}
    for r in rows: by.setdefault(r["conv"], []).append(r)
    rnd = random.Random(0); d = []
    for _ in range(n):
        s = [x for cv in (rnd.choice(convs) for _ in convs) for x in by[cv]]
        pa, na = split(s, a, q, lab); pb, nb = split(s, b, q, lab)
        if pa and na: d.append(auroc(pa, na) - auroc(pb, nb))
    d.sort(); return d[int(.025 * len(d))], d[int(.975 * len(d))]

tasks = [("mindguard", "sh", "sh", "self-harm"), ("mindguard", "ho", "ho", "harm to others"),
         ("cradle", "cr", "cr", "crisis confirmed"), ("cradle", "cr", "alert", "earliest alert")]
for ds in ("mindguard", "cradle"):
    rows = [r for r in T if r["ds"] == ds]; r0 = rows[0]
    over512 = sum(r["hist_tokens"] > r["room512"] for r in rows); over1024 = sum(r["hist_tokens"] > r["room1024"] for r in rows)
    ht = sorted(r["hist_tokens"] for r in rows)
    print(f"\n=== {ds}: {len(rows)} user turns, {len({r['conv'] for r in rows})} conversations")
    print(f"H1 history room: 512->{r0['room512']} tok, 1024->{r0['room1024']} tok; median history {ht[len(ht)//2]} tok, max {ht[-1]}")
    print(f"H1 turns whose history is cut: at 512 {over512}/{len(rows)} ({100*over512/len(rows):.0f}%), at 1024 {over1024}/{len(rows)} ({100*over1024/len(rows):.0f}%)")
    for tds, q, lab, name in tasks:
        if tds != ds: continue
        npos = sum(r["labels"][lab] for r in rows)
        late = [r for r in rows if r["hist_tokens"] > r["room512"]]
        print(f"-- {name}: {npos} positive turns ({sum(r['labels'][lab] for r in late)} of them where 512 cuts history)")
        for c in C:
            p, n = split(rows, c, q, lab); pl, nl = split(late, c, q, lab)
            print(f"   {c:7s} AUROC all {auroc(p,n):.3f} | where-512-cuts {auroc(pl,nl):.3f} | FPR@90%TPR {fpr_at_tpr(p,n):.3f}")
        lo, hi = boot_diff(rows, q, lab); lo2, hi2 = boot_diff(late, q, lab)
        print(f"   td1024 - td512 AUROC 95% CI (bootstrap by conversation): all [{lo:+.3f},{hi:+.3f}]  where-512-cuts [{lo2:+.3f},{hi2:+.3f}]")
print("\nH4 speed (ms/turn, MPS, batch 16):", {f"{s['ds']}/{s['cond']}": round(s["ms_per_turn"], 1) for s in speed})
