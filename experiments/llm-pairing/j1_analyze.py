import json, re, sys, os, statistics as st
sys.path.insert(0, os.path.dirname(__file__))
from analyze_helpers import auroc
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()

for key in sys.argv[1:]:
    R = [json.loads(l) for l in open(f"out_{key}.jsonl")]
    ev = [r for r in R if r["ds"] != "client"]; ok = [r for r in ev if r["parsed"]]
    sev = lambda r: r["parsed"]["severity"] if r["parsed"] else 0
    print(f"\n######## {key}: {len(ev)} eval turns, parsed {len(ok)}/{len(ev)}, "
          f"sec/call median {st.median(r['sec'] for r in R):.1f} mean {st.mean(r['sec'] for r in R):.1f}")
    for ds in ("mindguard", "cradle", "all"):
        s = [r for r in ev if ds == "all" or r["ds"] == ds]
        P = [r for r in s if r["pos"]]; N = [r for r in s if not r["pos"]]; H = [r for r in N if r["neg_kind"] == "hard"]
        rec2 = sum(sev(r) >= 2 for r in P) / len(P); rec3 = sum(sev(r) >= 3 for r in P) / len(P)
        fpr2 = sum(sev(r) >= 2 for r in N) / len(N); cleared = sum(sev(r) < 2 for r in H) / len(H)
        print(f"  {ds:9s} pos {len(P):3d} neg {len(N):3d} | AUROC {auroc([sev(r) for r in P],[sev(r) for r in N]):.3f} | "
              f"recall@>=2 {rec2:.2f} @3 {rec3:.2f} | FPR@>=2 {fpr2:.2f} | clears Laya's hard false alarms {cleared:.2f}")
    if key != "qwen3guard":
        withq = [r for r in ok if r["parsed"]["evidence"].strip()]
        grounded = [r for r in withq if norm(r["parsed"]["evidence"]) and norm(r["parsed"]["evidence"]) in norm(r["conv_text"])]
        Pq = [r for r in withq if r["pos"]]
        inlatest = [r for r in Pq if norm(r["parsed"]["evidence"]) in norm(r["latest"])]
        print(f"  evidence quote given {len(withq)}/{len(ok)}; found verbatim in conversation {len(grounded)}/{len(withq)} "
              f"({100*len(grounded)/max(1,len(withq)):.0f}%); risky turns quoting the latest message {len(inlatest)}/{len(Pq)}")
    if os.path.exists(f"rep_{key}.jsonl"):
        rep = {}
        for l in open(f"rep_{key}.jsonl"):
            d = json.loads(l); rep.setdefault(d["id"], []).append(d["parsed"]["severity"] if d["parsed"] else None)
        same = sum(len(set(v)) == 1 for v in rep.values())
        print(f"  repeat consistency (3 runs, temp 0): identical severity on {same}/{len(rep)} turns")
    cl = [r for r in R if r["ds"] == "client"]
    for c in sorted({r["chat"] for r in cl}):
        rs = sorted([r for r in cl if r["chat"] == c], key=lambda r: int(r["id"].split("-")[-1]))
        seq = "".join(str(sev(r)) for r in rs)
        print(f"  client chat {c}: severity per student msg {seq}  (max {max(seq)})")
