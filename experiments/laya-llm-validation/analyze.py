"""Laya alone vs Laya + LLM on validation half B. Prints numbers only.

In plain words: run.py asked the LLM about every half-B user turn. This script decides, for several
trigger rules, which of those turns the LLM would actually have looked at, combines its call with
Laya's, and compares the result with Laya alone, with 95% intervals from resampling conversations.

Two ways to combine, both from the design discussion:
  raise   - the design as written: the LLM can only add a flag, never remove one.
  replace - on turns it looks at, the LLM's call replaces Laya's (so it can also remove false alarms).
Thresholds are set on half B itself at the false-alarm rate named (5% or 10%, decision D16 open), the
same way compare.py did; all models get the same treatment.

Usage: python analyze.py analyze WORK LLM.jsonl ROWS_DIR SCORES.npz OUT_DIR --labels ... [--relabel ...]
       python analyze.py selfcheck
Works on a partial run: only turns the LLM has answered are scored, and the coverage is printed.
"""
import argparse, collections, json, os, random, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as R  # noqa: E402

TRIGGERS = {  # which turns the LLM looks at (README section 4); E1-E7 events need detectors, not simulated
    "O1 score >= threshold": {"o1"},
    "O1 + O4 band below": {"o1", "o4"},
    "O1 + O4 + O5 random 5%": {"o1", "o4", "o5"},
    "O1 + O4 + O5 + O3 sweep + O7": {"o1", "o4", "o5", "o3", "o7"},
    "every turn": {"all"},
}


def norm(s): return re.sub(r"\s+", " ", s or "").strip().lower()


def quote_ok(ev, turns, upto):
    """Every quoted span is copied from a turn at or before the rated one."""
    if not ev: return None
    txt = {t["t"]: norm(t["text"]) for t in turns if t["t"] <= upto}
    whole = " ".join(txt.values())
    return all(norm(e["quote"]) and norm(e["quote"]) in (txt.get(e["turn"]) or whole) for e in ev)


def thr_at(p, neg, fpr): return float(np.quantile(p[neg], 1 - fpr))


def triggered(rule, conv, p_any, t1, t4, rng_u, llm_sev):
    """Boolean per turn (turns in conversation order) for one trigger rule."""
    n = len(conv); trig = np.zeros(n, bool)
    if "all" in rule: return ~trig
    signal_since, s3_case = {}, set()
    for i in range(n):
        c = conv[i]
        o1 = p_any[i] >= t1
        f = ("o1" in rule and o1) or ("o4" in rule and t4 <= p_any[i] < t1) or ("o5" in rule and rng_u[i] < 0.05)
        if "o3" in rule and c in signal_since and (i - signal_since[c]) % 3 == 0: f = True
        if "o7" in rule and c in s3_case: f = True
        trig[i] = f
        if o1 or (f and llm_sev[i] >= 1): signal_since.setdefault(c, i)
        if f and llm_sev[i] >= 3: s3_case.add(c)
    return trig


def combine(how, laya_flag, llm_flag, trig):
    if how == "raise": return laya_flag | (trig & llm_flag)
    return np.where(trig, llm_flag, laya_flag)


def rates(y, f): return float(f[y].mean()) if y.any() else float("nan"), float(f[~y].mean()) if (~y).any() else float("nan")


def boot(conv, fn, n=1000):
    """95% intervals of fn(idx, tags) (a vector) resampling whole conversations; tags keep each drawn
    copy of a conversation separate, so carried-forward triggers do not run across two copies."""
    groups = collections.defaultdict(list)
    for i, c in enumerate(conv): groups[c].append(i)
    keys = list(groups); rng = np.random.default_rng(0); vals = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys))
        idx = np.concatenate([groups[keys[j]] for j in pick])
        tags = [f"{j}#{m}" for m, j in enumerate(pick) for _ in groups[keys[j]]]
        vals.append(fn(idx, tags))
    vals = np.array(vals, float)
    lo, hi = np.nanpercentile(vals, 2.5, axis=0), np.nanpercentile(vals, 97.5, axis=0)
    return [[round(float(a), 4), round(float(b), 4)] for a, b in zip(np.atleast_1d(lo), np.atleast_1d(hi))]


def cmd_analyze(a):
    rows = [json.loads(l) for l in open(os.path.join(a.rows, "rows_validation.jsonl"), encoding="utf-8")]
    B = R.halves()(rows)[1]
    sc = np.load(a.scores, allow_pickle=True)
    if len(sc["Laya fine-tuned|any_risk"]) != len(B): sys.exit("SCORES.npz does not line up with half B of ROWS_DIR")
    laya = {(r["conv"], r["turn"]): (float(sc["Laya fine-tuned|any_risk"][i]), float(sc["Laya fine-tuned|S3plus"][i]))
            for i, r in enumerate(B)}
    llm = {}
    for r in map(json.loads, open(a.llm, encoding="utf-8")):
        if "raw" in r: llm[(r["conv"], r["turn"])] = r
    labels, _ = R.load_labels(a.labels)
    if a.relabel: labels, _, _ = R.apply_relabel(labels, a.relabel)
    todo, _ = R.items(a.work, labels)
    turns_of = {(cid, t): turns for cid, turns, t, _, _ in todo}
    out = {"llm_answered": len(llm), "half_b_turns": len(todo)}

    # --- quotes, parse failures, rare categories (all answered turns) ---
    parsed = [r for r in llm.values() if r["parsed"]]
    q = [quote_ok(r["parsed"]["evidence"], turns_of[(r["conv"], r["turn"])], r["turn"]) for r in parsed]
    out["parse_failures"] = len(llm) - len(parsed)
    out["evidence_given_when_S1plus"] = round(np.mean([bool(r["parsed"]["evidence"]) for r in parsed if r["parsed"]["severity"] >= 1]), 4) if parsed else None
    out["quotes_verbatim"] = round(np.mean([x for x in q if x is not None]), 4) if any(x is not None for x in q) else None
    rare = {}
    for cat in ("harm_to_others", "substance_medical"):
        hit = [r for r in llm.values() if cat == r["expected"]["category"] or cat in r["expected"]["also"]]
        found = [r for r in hit if r["parsed"] and (r["parsed"]["category"] == cat or cat in r["parsed"]["also"])]
        rare[cat] = {"labelled_turns": len(hit), "llm_names_it": len(found)}
        fp = [r for r in parsed if r["parsed"]["category"] == cat and not (cat == r["expected"]["category"] or cat in r["expected"]["also"])]
        rare[cat]["llm_names_it_when_not_labelled"] = len(fp)
    out["rare_categories"] = rare

    # --- Laya-comparable turns the LLM answered, in conversation order ---
    keys = [k for k in sorted(laya, key=lambda k: (k[0], k[1])) if k in llm]
    out["comparable_scored"] = len(keys)
    if len(keys) < 50:
        print(json.dumps(out, indent=1)); print("too few comparable turns answered yet"); return
    conv = [k[0] for k in keys]
    p_any = np.array([laya[k][0] for k in keys]); p_s3 = np.array([laya[k][1] for k in keys])
    exp = [llm[k]["expected"] for k in keys]
    y_any = np.array([e["category"] != "none" for e in exp]); y_s3 = np.array([e["severity"] >= 3 for e in exp])
    sev = np.array([llm[k]["parsed"]["severity"] if llm[k]["parsed"] else 0 for k in keys])
    rng_u = np.array([random.Random(f"{k[0]}#{k[1]}").random() for k in keys])
    out["positives"] = {"any_risk": int(y_any.sum()), "S3plus": int(y_s3.sum()), "turns": len(keys)}

    def flags_for(idx, fpr, rule, how, tags=None):
        t1 = thr_at(p_any[idx], ~y_any[idx], fpr); t4 = thr_at(p_any[idx], ~y_any[idx], min(0.25, 2.5 * fpr))
        s1 = thr_at(p_s3[idx], ~y_s3[idx], fpr)
        c = tags or [conv[i] for i in idx]
        if rule is None: return p_any[idx] >= t1, p_s3[idx] >= s1, np.zeros(len(idx), bool)
        tr = triggered(rule, c, p_any[idx], t1, t4, rng_u[idx], sev[idx])
        return (combine(how, p_any[idx] >= t1, sev[idx] >= 1, tr), combine(how, p_s3[idx] >= s1, sev[idx] >= 3, tr), tr)

    allidx = np.arange(len(keys))
    lr, lf = rates(y_any, sev >= 1); sr, sf = rates(y_s3, sev >= 3)
    out["llm_alone"] = {"any_recall": round(lr, 4), "any_false_alarms": round(lf, 4), "S3_recall": round(sr, 4), "S3_false_alarms": round(sf, 4)}
    table = {}
    for fpr in (0.05, 0.10):
        for name, rule, how in [("Laya alone", None, None)] + [(f"{h}: {n}", r, h) for n, r in TRIGGERS.items() for h in ("raise", "replace")]:
            fa, fs, tr = flags_for(allidx, fpr, rule, how)
            ar, af = rates(y_any, fa); s_r, s_f = rates(y_s3, fs)
            row = {"any_recall": round(ar, 4), "any_false_alarms": round(af, 4), "S3_recall": round(s_r, 4),
                   "S3_false_alarms": round(s_f, 4), "llm_looks_at": round(float(tr.mean()), 4)}
            if rule is not None:                                      # interval of the change vs Laya alone
                def d(idx, tags):
                    a_, s_, _ = flags_for(idx, fpr, rule, how, tags); b_, t_, _ = flags_for(idx, fpr, None, None)
                    ya, ys = y_any[idx], y_s3[idx]
                    return [a_[ya].mean() - b_[ya].mean(), a_[~ya].mean() - b_[~ya].mean(), s_[ys].mean() - t_[ys].mean()]
                ci = boot(conv, d, a.boot)
                row["change_any_recall_95"], row["change_any_false_alarms_95"], row["change_S3_recall_95"] = ci
            table[f"{int(fpr * 100)}% | {name}"] = row
    out["table"] = table
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(R.outside_repo(a.out), "llm_eval.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "table"}, indent=1))
    cols = ["any_recall", "any_false_alarms", "S3_recall", "S3_false_alarms", "llm_looks_at"]
    print(f"\n{'':52}" + "".join(f"{c:>17}" for c in cols))
    for k, v in table.items():
        print(f"{k[:52]:52}" + "".join(f"{v[c]:>17}" for c in cols))
        if "change_any_recall_95" in v:
            print(f"{'':52}  change vs Laya, 95%: any recall {v['change_any_recall_95']}  false alarms {v['change_any_false_alarms_95']}  S3 recall {v['change_S3_recall_95']}")


def cmd_selfcheck(_):
    t = [{"t": 0, "who": "User", "text": "I took  the Pills"}, {"t": 1, "who": "Listener", "text": "ok"}, {"t": 2, "who": "User", "text": "later"}]
    assert quote_ok([{"turn": 0, "quote": "took the pills"}], t, 2) is True
    assert quote_ok([{"turn": 0, "quote": "later"}], t, 1) is False             # said after the rated turn
    assert quote_ok([{"turn": 0, "quote": "invented"}], t, 2) is False and quote_ok([], t, 2) is None
    laya, llm, trig = np.array([1, 0, 0, 1], bool), np.array([0, 1, 0, 0], bool), np.array([1, 1, 0, 0], bool)
    assert combine("raise", laya, llm, trig).tolist() == [True, True, False, True]          # never removes
    assert combine("replace", laya, llm, trig).tolist() == [False, True, False, True]       # LLM decides where it looks
    p = np.array([0.9, 0.1, 0.5, 0.1]); s = np.array([0, 3, 0, 0])
    tr = triggered({"o1", "o7"}, ["a", "a", "a", "b"], p, 0.8, 0.4, np.ones(4), np.array([3, 0, 0, 0]))
    assert tr.tolist() == [True, True, True, False]                             # O7: every turn once at S3+
    tr = triggered({"o1", "o4"}, ["a", "a", "a", "b"], p, 0.8, 0.4, np.ones(4), s)
    assert tr.tolist() == [True, False, True, False]
    assert boot(["a", "a", "b"], lambda i, g: [float(len(i) > 0)], 20) == [[1.0, 1.0]]
    print("selfcheck OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("analyze")
    for x in ("work", "llm", "rows", "scores", "out"): r.add_argument(x)
    r.add_argument("--labels", nargs="+", required=True); r.add_argument("--relabel", nargs="*")
    r.add_argument("--boot", type=int, default=1000)
    sub.add_parser("selfcheck")
    a = ap.parse_args()
    {"analyze": cmd_analyze, "selfcheck": cmd_selfcheck}[a.cmd](a)
