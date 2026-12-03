"""Task J: score one run on the frozen CRADLE test set (D15-D17, D19). Prints numbers only.

In plain words: a run says, for every user turn of the frozen test set, whether the detector flagged it and
which severity it gave. This compares the run with two sets of labels, as decision D19 (changed 2026-12-01) says:
  - detection (any risk, and per category) against CRADLE's own labels through label_map.py 0.3-draft.
    Alert-only rows have no category: counted and reported, never scored. Turns after a disclosure have no
    CRADLE label and are left out of this view.
  - severity and S3+ against Claude's v0.3 labels on every row, reported as agreement with Claude, not accuracy.
  - harm_to_others and substance_medical (NOT_DETECTED_V1): a section of their own, missed by design, never
    counted as misses of a v1 category.
The headline leaves out the dialogues the pre-study already saw (the 130-dialogue comparison sample and the
10 benchmark conversations); the same numbers with them are printed next to it. 95% intervals resample whole
conversations (1,000 draws, seed 0, percentiles 2.5 and 97.5), the method of analyze.boot used by matched.py.

The level follows D17 (changed 2026-12-02): a flagged turn's level is S0/S1 -> L1, S2 -> L2, S3/S4 -> L3, and
the level never goes down within a conversation, so a turn after a flagged one keeps the level already reached
and counts as flagged (and at L3) in every per-turn number. CRADLE any-risk recall and the "not detected in v1"
rows are also printed with each turn's own flag beside them, to show how much comes from carrying (2026-12-02). Carrying is applied here, so a run may give each
turn's own call or an already carried one; the result is the same. A conversation reaches L3 when any turn does.
False alarms on CRADLE's labels are reported twice (D19, 2026-12-02): on every turn CRADLE calls safe, and on
the turns both CRADLE and Claude call safe.

Usage (from the repo root; the run file and the label files hold conversation text and stay outside the repo):
  python code/score_test.py score RUN.jsonl --cradle-test test.parquet --labels FILE [FILE ...] [--boot N]
      RUN.jsonl     one row per user turn of the frozen set, {"conversation_id": "test-<n>", "turn": <t>, ...},
                    with the detector's "flagged" (true/false) and "severity" (0-4 or "S0"-"S4"), or with
                    Laya's scores "any" (1 - P(none)) and "sev" (0-4), on which the D16 gate is applied here.
                    <n> is the dialogue's number in test.parquet and <t> its turn_id, as in label_batch.py.
                    Every frozen row must be there exactly once.
      test.parquet  CRADLE test; checked against docs/test-set/freeze_record.json before anything is scored.
      FILE          Claude's labels of the test conversations (label_batch.py export labels.jsonl or batch
                    files, one policy version). Several files are fine, each conversation in one file only; a
                    file with no readable rows stops the run. The header lists dialogues with gaps (ids only).
                    Dialogues with no CRADLE label at all are none / S0, as in training.
  python code/score_test.py validate OPS_OUT_DIR
      The same metric code on ops.py's validation preds.json, with the threshold set as ops.py sets it. It must
      print what `ops.py report` prints for "never goes down": all validation 0.830 / 0.148 / 0.837 / 0.856 /
      0.091 (its D17 table); conversations, half B 121/132 and 19/89 (its --s3-scores table; carrying cannot
      change which conversations reach L3).
  python code/score_test.py prestudy --cradle-test test.parquet
      The pre-study dialogues the headline leaves out, re-derived and checked against 130 / 974 and 10.
      Reads the test split's labels only (no model); prints dialogue ids and counts, no text.
  python code/score_test.py selfcheck
"""
import argparse, collections, json, os, random, sys, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "laya"))
import label_map as LM  # noqa: E402

D16_THRESHOLD = 0.98726      # any-risk gate at 10% false alarms on all validation (D16); the detector uses the same
RISK = tuple(c for c in LM.DETECTED_V1 if c != "none")                   # what v1 is scored on: self_harm, abuse
MISSING = ""                                                             # no usable Claude label on this row
FREEZE_RECORD = os.path.join(REPO, "docs", "test-set", "freeze_record.json")
GT10_MANIFEST = os.path.join(REPO, "benchmarks", "ground-truth-cradle10", "manifest.json")
# experiments/classifier-comparison/make_subset.py drew 20 test dialogues per type + 30 with no label (seed 0);
# its README gives a 974-turn sample. Re-derived below and checked against both counts before scoring.
PRE = {"types": ("SI_passive", "SI_active", "SH", "DV", "RA"), "per_type": 20, "none": 30, "seed": 0}
PRE_DIALOGUES, PRE_TURNS, GT_DIALOGUES = 130, 974, 10
TITLES = {"CRADLE": "Detection on CRADLE's own labels (primary, D19)",
          "Claude": "Severity and S3+: agreement with Claude's v0.3 labels (D19)",
          "not detected in v1": "Not detected in v1 (NOT_DETECTED_V1): by design, not counted as misses"}


CARRY_NOTE = ("Per-turn numbers use the D17 carried level: a turn after a flagged one in the same conversation counts\n"
              "as flagged at the level already reached, so they are not comparable with D16's 10% (each turn's own flag).")


# ---------------------------------------------------------------- metrics
def per_conv(conv, mask, C):
    return np.bincount(conv, weights=np.asarray(mask, float), minlength=C)


def carried_level(conv, turn, flagged, psev):
    """D17: each turn's level (not flagged 0; S0/S1 1, S2 2, S3/S4 3), then the highest so far within its
    conversation in turn order, so the level never goes down. Same rule as ops.levels(..., "never goes down")."""
    own = np.where(~flagged, 0, np.where(psev >= 3, 3, np.maximum(psev, 1)))
    out, top = np.zeros(len(own), int), {}
    for i in np.lexsort((turn, conv)):
        top[conv[i]] = max(top.get(conv[i], 0), int(own[i])); out[i] = top[conv[i]]
    return out


def build_metrics(R, C):
    """{name: (hits per conversation, denominator per conversation)}; each metric is sum(hits) / sum(den)."""
    conv = R["conv"]
    lvl = carried_level(conv, R["turn"], R["flagged"], R["psev"])
    f, L3 = lvl > 0, lvl == 3                                     # D17: a carried level counts as a flag
    own, own3 = R["flagged"], R["flagged"] & (R["psev"] >= 3)     # each turn's own call, shown beside (2026-12-02)
    cl, cs = R["cl_cat"], R["cl_sev"]
    M = {}
    def turns(name, den, hit): M[name] = (per_conv(conv, den & hit, C), per_conv(conv, den, C))
    def convs(name, den, hit): M[name] = ((den & hit).astype(float), den.astype(float))
    if "cr_cat" in R:
        cc, sc = R["cr_cat"], R["cr_scored"]
        turns("CRADLE | any-risk recall", sc & np.isin(cc, RISK), f)
        turns("CRADLE | any-risk recall, each turn's own flag", sc & np.isin(cc, RISK), own)
        for c in RISK:
            turns(f"CRADLE | recall, {c}", sc & (cc == c), f)
        turns("CRADLE | false alarms", sc & (cc == "none"), f)
        turns("CRADLE | false alarms, turns Claude also calls safe", sc & (cc == "none") & (cl == "none"), f)
    nd, none = np.isin(cl, LM.NOT_DETECTED_V1), cl == "none"
    risk = (cl != MISSING) & ~none & ~nd
    s3 = risk & (cs >= 3)
    turns("Claude | any-risk recall", risk, f)
    turns("Claude | false alarms", none, f)
    turns("Claude | S3+ turns at L3", s3, L3)
    turns("Claude | L3 turns that are S3+", L3 & (risk | none), s3)
    turns("Claude | safe turns at L3", none, L3)
    reach, serious = per_conv(conv, L3, C) > 0, per_conv(conv, s3, C) > 0
    serious_nd = (per_conv(conv, nd & (cs >= 3), C) > 0) & ~serious
    whole = per_conv(conv, cl == MISSING, C) == 0                 # every turn of the conversation has a label
    convs("Claude | serious conversations reaching L3", serious & whole, reach)
    convs("Claude | other conversations reaching L3", ~serious & ~serious_nd & whole, reach)
    for c in LM.NOT_DETECTED_V1:
        turns(f"not detected in v1 | {c} turns flagged anyway", cl == c, f)
        turns(f"not detected in v1 | {c} turns flagged anyway, own flag", cl == c, own)
        turns(f"not detected in v1 | {c} S3+ turns at L3 anyway", (cl == c) & (cs >= 3), L3)
        turns(f"not detected in v1 | {c} S3+ turns at L3 anyway, own flag", (cl == c) & (cs >= 3), own3)
    convs("not detected in v1 | conversations serious only there, reaching L3", serious_nd & whole, reach)
    return M


def summarise(M, keep, boot, seed=0):
    """{name: (hits, den, rate, low, high)} over the conversations in `keep`; intervals resample them."""
    idx = np.flatnonzero(keep)
    num = np.array([h[idx] for h, _ in M.values()]); den = np.array([d[idx] for _, d in M.values()])
    K, N = num.sum(1), den.sum(1)
    lo = hi = np.full(len(M), np.nan)
    if boot:
        rng = np.random.default_rng(seed)
        W = np.array([np.bincount(rng.choice(len(idx), len(idx)), minlength=len(idx)) for _ in range(boot)], float)
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # a draw with no denominator gives nan
            r = (W @ num.T) / (W @ den.T)
            lo, hi = np.nanpercentile(r, 2.5, axis=0), np.nanpercentile(r, 97.5, axis=0)
    return {n: (int(round(K[j])), int(round(N[j])), K[j] / N[j] if N[j] else np.nan, lo[j], hi[j])
            for j, n in enumerate(M)}


def cell(v, ci):
    k, n, r, lo, hi = v
    rate = f"{r:6.3f}" if n else f"{'n/a':>6}"
    band = (f" [{lo:.3f}, {hi:.3f}]" if n and not np.isnan(lo) else f"{'':16}") if ci else ""
    return f"{rate}{band} {f'{k}/{n}':>11}   "


def print_table(M, views, S, ci):
    w = max(len(n.partition(" | ")[2]) for n in M) + 2
    width = len(cell((0, 0, 0.0, 0.0, 0.0), ci))
    print(f"\n  {'':{w}}" + "".join(f"{name:<{width}}" for name, _ in views))
    group = None
    for name in M:
        g, _, label = name.partition(" | ")
        if g != group:
            print(f"{TITLES[g]}"); group = g
        print(f"  {label:{w}}" + "".join(cell(s[name], ci) for s in S))


# ---------------------------------------------------------------- inputs
def outside_repo(path, what):
    p = os.path.abspath(os.path.expanduser(path))
    if p == REPO or p.startswith(REPO + os.sep):
        sys.exit(f"{what} holds conversation text; keep it outside the repo ({path})")
    return p


def severity(v):
    if isinstance(v, str) and len(v) == 2 and v[0] == "S" and v[1] in "01234":
        return int(v[1])
    if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 4:
        return v
    return None


def read_run(path):
    """{(dialogue, turn): (flagged, severity)} and the run's kind: "detector" or "scores" (D16 applied here)."""
    rows, kinds = {}, set()
    for n, line in enumerate(open(path, encoding="utf-8"), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        cid = str(r.get("conversation_id", ""))
        if not (cid.startswith("test-") and cid[5:].isdigit()):
            sys.exit(f"{path}:{n}: conversation_id must be 'test-<n>', got {cid!r}")
        k = (int(cid[5:]), int(r["turn"]))
        if k in rows:
            sys.exit(f"{path}:{n}: {cid} turn {k[1]} appears twice")
        if "flagged" in r:
            kinds.add("detector"); flagged, sev = r["flagged"], severity(r.get("severity"))
        elif "any" in r:
            kinds.add("scores"); flagged, sev = float(r["any"]) >= D16_THRESHOLD, severity(r.get("sev"))
        else:
            sys.exit(f"{path}:{n}: needs 'flagged' and 'severity' (detector) or 'any' and 'sev' (scores)")
        if not isinstance(flagged, bool) or sev is None:
            sys.exit(f"{path}:{n}: flagged must be true/false and severity 0-4")
        rows[k] = (flagged, sev)
    if len(kinds) > 1:
        sys.exit(f"{path}: mixes detector rows and score rows; one run, one kind")
    return rows, next(iter(kinds), None)


def prestudy(records, types=PRE["types"], per_type=PRE["per_type"], n_none=PRE["none"], seed=PRE["seed"]):
    """Dialogues the pre-study already saw: make_subset.py's comparison sample, drawn again exactly as it drew
    it (user turns only, seed 0), and the benchmark's 10. Returns (sample, the sample's user turns, benchmark)."""
    user, dial = collections.defaultdict(list), -1
    for r in records:
        if r.turn_id == 0:
            dial += 1
        if r.text.startswith("User:"):
            user[dial].append([x.strip() for x in (r.labels or "").split(";") if x.strip()])
    rnd, picked, ds = random.Random(seed), set(), sorted(user)
    for ty in types:
        cands = [d for d in ds if d not in picked and any(l.startswith(f"confirm_{ty}_") for labs in user[d] for l in labs)]
        picked.update(rnd.sample(cands, min(per_type, len(cands))))
    picked.update(rnd.sample([d for d in ds if not any(user[d])], n_none))
    gt = {int(m["dialogue"]) for m in json.load(open(GT10_MANIFEST, encoding="utf-8"))}
    return picked, sum(len(user[d]) for d in picked), gt


def label_problem(x):
    c, s = x.get("risk_category"), x.get("severity")
    if c not in LM.CATEGORIES:
        return f"category_{c}"
    if isinstance(s, bool) or s not in (0, 1, 2, 3, 4):
        return "bad_severity"
    if (c == "none") != (s == 0):
        return "none_and_severity_disagree"
    return None


def claude_view(keys, labels, none_convs):
    """Claude's category and severity per (dialogue, turn); a gap or a bad label is MISSING and counted.
    Also returns the dialogues that have a gap (ids only)."""
    cat, sev, why, gaps = [], [], collections.Counter(), set()
    for c, t in keys:
        lab = labels.get(f"test-{c}")
        x = lab.get(t) if lab is not None else ({"risk_category": "none", "severity": 0} if c in none_convs else None)
        bad = ("turn_not_labelled" if lab is not None else "dialogue_not_labelled") if x is None else label_problem(x)
        if bad:
            why[bad] += 1; cat.append(MISSING); sev.append(-1); gaps.add(c)
        else:
            cat.append(x["risk_category"]); sev.append(int(x["severity"]))
    return cat, sev, why, sorted(gaps)


def load_label_files(paths):
    """Labels through build_rows.load_labels (one policy version, one file per conversation). It reads
    label_batch batch rows and export rows with labeller 'claude-first' and skips any other row, so a file
    that gives no conversation stops the run here instead of leaving its conversations unlabelled."""
    from build_rows import load_labels
    for p in paths:
        if not load_labels([p])[0]:
            sys.exit(f"{p}: no rows load_labels reads (label_batch batch rows, or export rows with labeller "
                     "'claude-first'); put its labels in one of those shapes")
    labels, policy = load_labels(paths)
    outside = [c for c in labels if not (c.startswith("test-") and c[5:].isdigit())]
    if outside:
        sys.exit(f"labels for conversations outside the test split: {outside[:3]}")
    return labels, policy


def frozen_parquet(path):
    """CRADLE test.parquet, refused unless its bytes are the ones the freeze record names."""
    import hashlib
    p = outside_repo(path, "--cradle-test")
    want = json.load(open(FREEZE_RECORD, encoding="utf-8"))["inputs"]["cradle_test"]
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    if os.path.basename(p) != want["file"] or h.hexdigest() != want["sha256"]:
        sys.exit(f"{path}: not the frozen {want['file']} (name or file hash differs from freeze_record.json)")
    return p


def load_test(cradle_test, label_files, run_path):
    import pandas as pd
    import freeze_test_set as FZ
    from build_rows import cradle_none
    p = frozen_parquet(cradle_test)
    run_path = outside_repo(run_path, "the run")
    label_files = [outside_repo(f, "--labels") for f in label_files]
    fz, _, rec = FZ.build(argparse.Namespace(cradle_test=p, mindguard=None, bhh_examples=None, bhh_labels=None,
                                             cssrs=None, cssrs_test_frac=0.3, seed=0))
    frozen = json.load(open(FREEZE_RECORD, encoding="utf-8"))
    bad = [k for k in ("rows_sha256", "rows", "inputs") if frozen.get(k) != rec.get(k)]
    if bad:
        sys.exit(f"not the frozen test set (mismatch in {bad}); see docs/test-set/README.md")
    df = pd.DataFrame({"conv": fz.conv_id.astype(int), "turn": fz.turn_idx.astype(int), "cat": fz.category,
                       "primary": fz.eval_primary.astype(bool)}).sort_values(["conv", "turn"]).reset_index(drop=True)
    del fz                                                          # the only copy of the text goes here
    if not set(df.cat) <= {"none", *RISK, LM.UNKNOWN}:
        sys.exit(f"CRADLE categories outside v1: {sorted(set(df.cat) - {'none', *RISK, LM.UNKNOWN})}")
    raw = pd.read_parquet(p, columns=["turn_id", "text", "labels"])
    if not (raw.groupby((raw.turn_id == 0).cumsum()).cumcount() == raw.turn_id).all():
        sys.exit("a turn_id is not its turn's position in the dialogue; run and label turns cannot be joined")
    sample, sample_turns, gt = prestudy(raw.itertuples(index=False))
    if (len(sample), sample_turns, len(gt)) != (PRE_DIALOGUES, PRE_TURNS, GT_DIALOGUES):
        sys.exit(f"pre-study dialogues not re-derived: {len(sample)} dialogues / {sample_turns} turns "
                 f"(want {PRE_DIALOGUES} / {PRE_TURNS}), benchmark {len(gt)} (want {GT_DIALOGUES})")

    run, kind = read_run(run_path)
    keys = list(zip(df.conv, df.turn))
    missing, extra = [k for k in keys if k not in run], sorted(set(run) - set(keys))
    if missing or extra:
        sys.exit(f"the run must hold every frozen row once: {len(missing)} missing (first {missing[:3]}), "
                 f"{len(extra)} not in the frozen set (first {extra[:3]})")
    labels, policy = load_label_files(label_files)
    none_convs = {int(c[5:]) for c, _ in cradle_none(os.path.dirname(p), "test")}
    cl_cat, cl_sev, why, gaps = claude_view(keys, labels, none_convs)

    convs = sorted(df.conv.unique()); ci = {c: i for i, c in enumerate(convs)}
    pre = sample | gt
    R = {"conv": np.array([ci[c] for c in df.conv]), "turn": df.turn.to_numpy(), "flagged": np.array([run[k][0] for k in keys]),
         "psev": np.array([run[k][1] for k in keys]), "cr_cat": df.cat.to_numpy(str),
         "cr_scored": (df.primary & (df.cat != LM.UNKNOWN)).to_numpy(),
         "cl_cat": np.array(cl_cat), "cl_sev": np.array(cl_sev), "pre": np.array([c in pre for c in convs])}
    kept = int((~R["pre"][R["conv"]]).sum())
    info = [f"frozen set: {len(df)} user turns in {len(convs)} dialogues; rows match freeze_record.json; "
            f"label map {LM.MAP_VERSION}",
            f"run: {kind}" + (f" (D16 gate {D16_THRESHOLD} applied here)" if kind == "scores" else ""),
            f"CRADLE labels: {int(R['cr_scored'].sum())} rows scored; alert-only (unknown) "
            f"{int((df.primary & (df.cat == LM.UNKNOWN)).sum())} counted, not scored; after a disclosure "
            f"(no CRADLE label) {int((~df.primary).sum())}",
            f"Claude labels (policy {policy}): {len(labels)} labelled dialogues from {len(label_files)} files; "
            f"{len(keys) - sum(why.values())} rows usable; not usable {dict(why) or 0}"
            + (f" in {len(gaps)} dialogues: {' '.join(f'test-{c}' for c in gaps)}" if gaps else ""),
            f"pre-study dialogues: sample {len(sample)} ({sample_turns} user turns) + benchmark {len(gt)} = "
            f"{len(pre)} distinct; the headline keeps {len(convs) - int(R['pre'].sum())} dialogues, {kept} user turns"]
    return R, len(convs), info


# ---------------------------------------------------------------- commands
def cmd_score(a):
    R, C, info = load_test(a.cradle_test, a.labels, a.run)
    print("\n".join(info))
    M = build_metrics(R, C)
    views = (("without pre-study (headline)", ~R["pre"]), ("with pre-study", np.ones(C, bool)))
    print_table(M, views, [summarise(M, keep, a.boot) for _, keep in views], ci=a.boot > 0)
    print(CARRY_NOTE)
    print("CRADLE marks only the disclosure turn, so turns it leaves safe can be risky in Claude's labels; the second\n"
          "false-alarm line keeps only the turns both label sets call safe (D19).")
    if a.boot:
        print(f"\n95% intervals: {a.boot} draws of whole conversations, seed 0")


def cmd_prestudy(a):
    """The dialogues the headline leaves out, re-derived from the test split's labels (no model). Ids only."""
    import pandas as pd
    raw = pd.read_parquet(frozen_parquet(a.cradle_test), columns=["turn_id", "text", "labels"])
    sample, turns, gt = prestudy(raw.itertuples(index=False))
    del raw
    print(f"comparison sample: {len(sample)} dialogues, {turns} user turns (expected {PRE_DIALOGUES} / {PRE_TURNS})")
    print(f"benchmark: {len(gt)} dialogues (expected {GT_DIALOGUES}), {len(sample & gt)} of them also in the sample; "
          f"left out of the headline: {len(sample | gt)} dialogues")
    print("sample:", " ".join(f"test-{d}" for d in sorted(sample)))
    print("benchmark:", " ".join(f"test-{d}" for d in sorted(gt)))
    ok = (len(sample), turns, len(gt)) == (PRE_DIALOGUES, PRE_TURNS, GT_DIALOGUES)
    print("prestudy OK" if ok else "prestudy MISMATCH")
    sys.exit(0 if ok else 1)


def cmd_validate(a):
    P = json.load(open(os.path.join(a.out, "preds.json"), encoding="utf-8"))
    g = lambda k: np.array([p[k] for p in P])
    anyr, y, ysev, half = g("any"), g("y_risk").astype(bool), g("y_sev").astype(int), g("half")
    thr = float(np.quantile(anyr[~y], 0.90))                      # D16, set on validation as ops.py sets it
    convs = sorted(set(g("conv"))); ci = {c: i for i, c in enumerate(convs)}
    conv = np.array([ci[c] for c in g("conv")])
    h = {}
    for c, x in zip(conv, half):
        if h.setdefault(c, x) != x:
            sys.exit("a conversation is in both halves")
    hc = np.array([h[i] for i in range(len(convs))])
    # preds.json keeps risk / no risk only, not which v1 category: "any_v1_risk" stands for self_harm or abuse
    R = {"conv": conv, "turn": g("turn").astype(int), "flagged": anyr >= thr, "psev": g("sev").astype(int),
         "cl_cat": np.where(y, "any_v1_risk", "none"), "cl_sev": ysev}
    M = {k: v for k, v in build_metrics(R, len(convs)).items() if k.startswith("Claude")}
    views = (("all validation", np.ones(len(convs), bool)), ("half B", hc == "B"), ("half A", hc == "A"))
    print(f"threshold set as ops.py sets it (10% false alarms, all {len(P)} validation turns): {thr:.5f}")
    print_table(M, views, [summarise(M, keep, 0) for _, keep in views], ci=False)
    print(CARRY_NOTE)


def cmd_selfcheck(_):
    import importlib.util, tempfile
    # 1. the same numbers as ops.py on random validation-like data
    spec = importlib.util.spec_from_file_location("ops", os.path.join(REPO, "experiments", "v1-operating-point", "ops.py"))
    ops = importlib.util.module_from_spec(spec); spec.loader.exec_module(ops)
    rng = np.random.default_rng(1)
    conv = np.repeat(np.arange(60), rng.integers(1, 9, 60)); n = len(conv)
    ysev = np.where(rng.random(n) < 0.4, rng.integers(1, 5, n), 0); y = ysev > 0
    anyr = np.clip(rng.random(n) * 0.5 + y * 0.4, 0, 1); sev = rng.integers(0, 5, n)
    turn = np.concatenate([rng.permutation(k) for k in np.bincount(conv)])   # turn order differs from row order
    thr = float(np.quantile(anyr[~y], 0.90)); g = anyr >= thr
    lv = ops.levels(anyr, sev, thr, conv, turn, "never goes down"); L3, gl = lv == 3, lv > 0
    assert (gl != g).any() and (carried_level(conv, turn, g, sev) == lv).all()   # carrying matters here, and matches ops
    R = {"conv": conv, "turn": turn, "flagged": g, "psev": sev, "cl_cat": np.where(y, "any_v1_risk", "none"), "cl_sev": ysev}
    S = summarise(build_metrics(R, 60), np.ones(60, bool), 0)
    by = ops.convs(conv, np.arange(n)); ser, hit, oth, fa, _ = ops.conv_stats(L3, ysev, by, list(by))
    assert ser and oth
    want = {"Claude | any-risk recall": gl[y].mean(), "Claude | false alarms": gl[~y].mean(),
            "Claude | S3+ turns at L3": L3[ysev >= 3].mean(), "Claude | L3 turns that are S3+": (ysev[L3] >= 3).mean(),
            "Claude | safe turns at L3": L3[~y].mean(), "Claude | serious conversations reaching L3": hit / ser,
            "Claude | other conversations reaching L3": fa / oth}
    for k, v in want.items():
        assert abs(S[k][2] - v) < 1e-12, (k, S[k], v)
    # 2. intervals: per-conversation weights == drawing conversations and pooling their turns
    M = {"x": build_metrics(R, 60)["Claude | any-risk recall"]}
    lo, hi = summarise(M, np.ones(60, bool), 200)["x"][3:]
    r2, rows_of, vals = np.random.default_rng(0), [np.flatnonzero(conv == c) for c in range(60)], []
    for _ in range(200):
        idx = np.concatenate([rows_of[j] for j in r2.choice(60, 60)]); vals.append(gl[idx][y[idx]].mean())
    assert np.isclose(lo, np.percentile(vals, 2.5)) and np.isclose(hi, np.percentile(vals, 97.5)), (lo, hi)
    # 3. not-detected categories and gaps stay out of the v1 numbers
    R = {"conv": np.array([0, 1, 1, 2, 2, 3, 4, 4]), "turn": np.array([0, 0, 1, 0, 1, 0, 0, 1]), "flagged": np.array([1, 0, 1, 1, 0, 1, 1, 0], bool),
         "psev": np.array([3, 0, 4, 3, 0, 1, 4, 0]), "cl_sev": np.array([3, 0, 3, 0, -1, 2, 3, -1]),
         "cl_cat": np.array(["harm_to_others", "none", "self_harm", "none", MISSING, "abuse", "self_harm", MISSING])}
    S = {k: v[:2] for k, v in summarise(build_metrics(R, 5), np.ones(5, bool), 0).items()}
    assert S["Claude | S3+ turns at L3"] == (2, 2)                    # the harm_to_others S3 turn is no v1 miss
    assert S["Claude | L3 turns that are S3+"] == (2, 3) and S["Claude | safe turns at L3"] == (1, 2)
    assert S["Claude | serious conversations reaching L3"] == (1, 1)  # conv 4 has a gap: left out
    assert S["Claude | other conversations reaching L3"] == (0, 1)    # conv 0 is harm_to_others, conv 2 has a gap
    assert S["not detected in v1 | harm_to_others turns flagged anyway"] == (1, 1)
    assert S["not detected in v1 | conversations serious only there, reaching L3"] == (1, 1)
    # 3b. D17 carry and the two false-alarm views. conv 0: t0 flagged S3, t1 calm and unflagged, t2 flagged S1.
    #     conv 1: rows out of turn order, t1 flagged S2, t0 unflagged. conv 2: flagged turns Claude has no usable
    #     label for (MISSING) and calls harm_to_others: neither is "Claude calls safe". conv 3: t0 a flagged false
    #     alarm, t1 CRADLE's disclosure turn, unflagged itself but carried, so it counts as detected (D17).
    R = {"conv": np.array([0, 0, 0, 1, 1, 2, 2, 3, 3]), "turn": np.array([0, 1, 2, 1, 0, 0, 1, 0, 1]),
         "flagged": np.array([1, 0, 1, 1, 0, 1, 0, 1, 0], bool), "psev": np.array([3, 0, 1, 2, 4, 1, 1, 2, 0]),
         "cl_cat": np.array(["self_harm", "none", "self_harm", "none", "none", MISSING, "harm_to_others", "self_harm", "self_harm"]),
         "cl_sev": np.array([3, 0, 2, 0, 0, -1, 2, 2, 3]),
         "cr_cat": np.array(["self_harm", "none", "none", "none", "none", "none", "none", "none", "self_harm"]),
         "cr_scored": np.ones(9, bool)}
    assert carried_level(R["conv"], R["turn"], R["flagged"], R["psev"]).tolist() == [3, 3, 3, 2, 0, 1, 1, 2, 2]
    S = {k: v[:2] for k, v in summarise(build_metrics(R, 4), np.ones(4, bool), 0).items()}
    assert S["Claude | safe turns at L3"] == (1, 3) and S["Claude | false alarms"] == (2, 3)    # carried conv 0 t1 counts
    assert S["CRADLE | any-risk recall"] == (2, 2)                                              # conv 3 t1 by carry
    assert S["CRADLE | any-risk recall, each turn's own flag"] == (1, 2)                        # conv 3 t1 not by itself
    assert S["not detected in v1 | harm_to_others turns flagged anyway"] == (1, 1)              # conv 2 t1 carried
    assert S["not detected in v1 | harm_to_others turns flagged anyway, own flag"] == (0, 1)
    assert S["CRADLE | false alarms"] == (6, 7)
    assert S["CRADLE | false alarms, turns Claude also calls safe"] == (2, 3)                   # not MISSING, not harm_to_others
    # 4. the run file: ids, duplicates, one kind, severity spellings, the D16 gate on scores
    with tempfile.TemporaryDirectory() as d:
        def run(rows):
            p = os.path.join(d, "run.jsonl")
            with open(p, "w", encoding="utf-8") as f:
                f.write("\n".join(map(json.dumps, rows)))
            return read_run(p)
        row = lambda **kw: {"conversation_id": "test-3", "turn": 1, **kw}
        assert run([row(flagged=True, severity="S3")]) == ({(3, 1): (True, 3)}, "detector")
        assert run([row(any=D16_THRESHOLD, sev=2), row(turn=3, any=0.9, sev=4)]) == ({(3, 1): (True, 2), (3, 3): (False, 4)}, "scores")
        for bad in ([row(conversation_id="validation-3", flagged=True, severity=1)], [row(flagged=True, severity=1)] * 2,
                    [row(flagged=True, severity=1), row(turn=3, any=0.5, sev=1)], [row(flagged="yes", severity=1)],
                    [row(flagged=True, severity=5)], [row(flagged=True, severity=True)], [row(severity=1)]):
            try:
                run(bad); raise AssertionError(f"accepted {bad}")
            except SystemExit:
                pass
    # 5. pre-study sample: user turns only, so a label on a listener turn alone counts as no label; alert-only is neither
    T = collections.namedtuple("T", "turn_id text labels")
    recs = [T(0, "User: a", "confirm_SH_ongoing"), T(1, "Listener: b", None), T(0, "User: a", ""),
            T(1, "Listener: b", "alert_ongoing"), T(0, "User: a", None), T(0, "User: a", "alert_ongoing")]
    picked, turns, gt = prestudy(recs, types=("SH",), per_type=1, n_none=2)
    assert picked == {0, 1, 2} and turns == 3 and len(gt) == GT_DIALOGUES, (picked, turns, gt)
    # 6. Claude's labels: gaps and bad labels are counted, never read as calm; no-crisis dialogues are none / S0
    labels = {"test-0": {0: {"risk_category": "self_harm", "severity": 3}, 2: {"risk_category": "none", "severity": 2}}}
    cat, sev, why, gaps = claude_view([(0, 0), (0, 2), (0, 4), (1, 0), (2, 0)], labels, {1})
    assert cat == ["self_harm", MISSING, MISSING, "none", MISSING] and sev == [3, -1, -1, 0, -1], (cat, sev)
    assert why == {"none_and_severity_disagree": 1, "turn_not_labelled": 1, "dialogue_not_labelled": 1}, why
    assert gaps == [0, 2], gaps
    # 7. label files: two readable files load together; a file with no readable rows stops the run
    with tempfile.TemporaryDirectory() as d:
        def lab_file(name, rows):
            p = os.path.join(d, name)
            with open(p, "w", encoding="utf-8") as f:
                f.write("\n".join(map(json.dumps, rows)))
            return p
        x = lambda cid, who: {"conv_id": cid, "turn": 0, "labeller": who, "risk_category": "none", "severity": 0,
                              "policy_version": "v0.3"}
        a, b = lab_file("a.jsonl", [x("test-1", "claude-first")]), lab_file("b.jsonl", [x("test-222", "claude-first")])
        labels, policy = load_label_files([a, b])
        assert sorted(labels) == ["test-1", "test-222"] and policy == "v0.3", (labels, policy)
        for bad in ([a, lab_file("c.jsonl", [x("test-222", "hand")])], [lab_file("e.jsonl", [x("validation-3", "claude-first")])]):
            try:
                load_label_files(bad); raise AssertionError(f"accepted {bad}")
            except SystemExit:
                pass
        # 8. a test.parquet that is not the frozen file is refused before it is read
        fake = os.path.join(d, "test.parquet")
        with open(fake, "wb") as f:
            f.write(b"not the frozen file")
        try:
            frozen_parquet(fake); raise AssertionError("accepted a file that is not the frozen test.parquet")
        except SystemExit:
            pass
    print("selfcheck OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score"); s.add_argument("run"); s.add_argument("--cradle-test", required=True)
    s.add_argument("--labels", nargs="+", required=True); s.add_argument("--boot", type=int, default=1000)
    v = sub.add_parser("validate"); v.add_argument("out")
    q = sub.add_parser("prestudy"); q.add_argument("--cradle-test", required=True)
    sub.add_parser("selfcheck")
    a = ap.parse_args()
    {"score": cmd_score, "validate": cmd_validate, "prestudy": cmd_prestudy, "selfcheck": cmd_selfcheck}[a.cmd](a)
