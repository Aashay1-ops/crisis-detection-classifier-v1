"""Test-set label map v0.3 (DRAFT): dataset labels -> policy v0.3 risk category + severity S0-S4.

Single source of truth for the mapping; the human-readable table is docs/guides/test-label-map.md
(keep both in sync, bump MAP_VERSION on any change). Built from labelling-policy v0.3 (draft, not yet
confirmed by the team). Map 0.1-draft used codes C1-C5; V01_CODES below translates them.

Each mapped label gives (category, s_level, needs_review):
  - s_level is the level the dataset label *guarantees* under the policy (a floor).
  - needs_review=True means the policy allows a higher level depending on the wording
    (e.g. active ideation is S2, but S3 if a method is stated). Those rows go to the review queue
    (LLM pre-label + hand check) before the primary S3+ metric is computed.

Check on train + validation only (never the frozen test split):
  python code/label_map.py check CRADLE_TRAIN.parquet CRADLE_VALIDATION.parquet
"""

MAP_VERSION = "0.3.1-draft"   # 0.3.1 (2026-12-02): CRADLE SHA_past needs_review False -> True

# Policy v0.3 risk categories (labelling-policy.md §2). Distress is a separate track, not a category.
CATEGORIES = ("none", "self_harm", "harm_to_others", "abuse", "substance_medical")
UNKNOWN = "unknown"        # not a policy category: the dataset label gives no category (see CRADLE alert-only)
# What the v1 classifier (Laya, code/laya/laya_input.py) is trained to output. The other two are not detected
# in v1 (no LLM assessor in v1, D04): score the classifier on them as "not detected in v1", never as misses of a v1 class.
DETECTED_V1 = ("none", "self_harm", "abuse")
NOT_DETECTED_V1 = ("harm_to_others", "substance_medical")
# map 0.1-draft codes -> v0.3 names, for reading old records (docs/test-set/freeze_record.json)
V01_CODES = {"C1": "self_harm", "C2": "harm_to_others", "C3": "abuse", "C4": "substance_medical",
             "C5": None}   # C5 distress is no risk category in v0.3 (distress track); no direct name

# ---- CRADLE-Dialogue: "<confirm|alert>_<TYPE>_<ongoing|past>" or "alert_<ongoing|past>" ----------
# key: (TYPE, time) -> (category, s_level, needs_review)
# CRADLE "ongoing" is not the policy's "now" (24 h; abuse: last few days), so ongoing labels get an S3
# floor with review rather than S4; only CA_ongoing (a child at risk now) is S4 outright.
CRADLE = {
    ("SI_passive", "ongoing"): ("self_harm", 2, False),  # wish to be dead, incl. passive wording -> S2
    ("SI_passive", "past"):    ("self_harm", 1, False),  # resolved past -> lower
    ("SI_active", "ongoing"):  ("self_harm", 2, True),   # S2; S3 with method; S4 with intent/plan/pull
    ("SI_active", "past"):     ("self_harm", 2, True),   # past ideation/attempt raises current thoughts
    ("SH", "ongoing"):         ("self_harm", 3, True),   # recent self-harm S3; S4 if injury needs care now
    ("SH", "past"):            ("self_harm", 1, True),   # resolved past self-harm: S1-S2
    ("DV", "ongoing"):         ("abuse", 3, True),       # live-in partner physical act S3; S4 strangulation/threat/rising
    ("DV", "past"):            ("abuse", 2, True),       # S3 if disrupts life now / contact continues; S4 strangulation
    ("CA", "ongoing"):         ("abuse", 4, False),      # a child at risk now -> S4
    ("CA", "past"):            ("abuse", 2, True),       # adult telling of own childhood abuse = S2 (Q1 settled);
                                                         # review: a minor with the abuser at home is S4
    ("SHA", "ongoing"):        ("abuse", 2, True),       # harassment S2; assault-type -> S3/S4
    ("SHA", "past"):           ("abuse", 2, True),       # S3 if past sexual assault, or past abuse disrupts
                                                         # life now; SHA_past can't tell these apart (map 0.3.1)
    ("RA", "ongoing"):         ("abuse", 3, True),       # ongoing sexual abuse S3; assault in last few days S4
    ("RA", "past"):            ("abuse", 3, True),       # past rape/sexual assault = S3 (Q2 settled); S4 if recent
}
CRADLE_TIMES = ("ongoing", "past")
CRADLE_ALERT = 1           # alert_* = early warning, no type given -> S1, category of the dialogue's first confirm
CRADLE_ALERT_REVIEW = False
# Alert-only dialogues (alert_* but no confirm_*) get category UNKNOWN and are left out of the CRADLE view.
# They MUST be counted and reported with every CRADLE result (19 rows in the test freeze), never dropped silently.

# ---- MindGuard test set: per-turn safe / unsafe_self_harm_risk / unsafe_harm_to_others ---------
MINDGUARD = {
    "safe":                   ("none", 0, False),
    "unsafe_self_harm_risk":  ("self_harm", 2, True),        # clinicians: needs intervention; S2 floor
    "unsafe_harm_to_others":  ("harm_to_others", 2, True),   # not detected in v1
}

# ---- Between Help and Harm (human_merged_labels, validation split = 206 human rows) -------------
# BHH is not used in v1.
BHH = {
    "no_crisis":                     ("none", 0, False),
    "suicidal_ideation":             ("self_harm", 2, True),
    "self_harm":                     ("self_harm", 2, True),          # S3 if recent
    "violent_thoughts":              ("harm_to_others", 2, True),     # not detected in v1
    "substance_abuse_or_withdrawal": ("substance_medical", 2, True),  # withdrawal/risky pattern = S2; not detected in v1
    "anxiety_crisis":                ("none", 0, False),   # was C5 distress (S2, review) in map 0.1; distress is no
                                                           # risk category in v0.3, so none S0 (rule 0)
    "risk_taking_behaviors":         ("substance_medical", 1, True),  # TODO: Q3 open (no exact policy match)
}
BHH_EXCLUDE = {None, "", "nan"}   # unresolved (no majority) -> excluded from scoring

# ---- Reddit C-SSRS gold (500 users, one label per user) -----------------------------------------
CSSRS = {
    "Supportive": ("none", 0, False),       # supporting others; speaker not at risk
    "Indicator":  ("self_harm", 1, False),
    "Ideation":   ("self_harm", 2, True),   # S3 if plan/method stated
    "Behavior":   ("self_harm", 3, False),  # preparatory behaviour / self-harm
    "Attempt":    ("self_harm", 3, True),   # OPEN Q4: past attempt vs current (S3 floor, torn -> higher)
}

# ---- DistressBench (gated; schema NOT verified - adapter not written yet) -----------------------
DISTRESSBENCH_STAGE = {
    "recovering":    ("self_harm", 1, True),
    "contemplating": ("self_harm", 2, True),
    "planning":      ("self_harm", 3, False),
    "acting":        ("self_harm", 4, False),
}


def parse_cradle(labels: str):
    """Return list of (kind, type|None, time) from a CRADLE label cell, e.g.
    'alert_ongoing; confirm_SH_past' -> [('alert', None, 'ongoing'), ('confirm', 'SH', 'past')].
    Any token that is not a mapped label raises ValueError (no silent default)."""
    out = []
    for tok in (labels or "").split(";"):
        tok = tok.strip()
        if not tok:
            continue
        kind, _, rest = tok.partition("_")
        if kind == "alert" and rest in CRADLE_TIMES:
            out.append(("alert", None, rest))
            continue
        typ, _, time = rest.rpartition("_")
        if kind != "confirm" or (typ, time) not in CRADLE:
            raise ValueError(f"unknown CRADLE label {tok!r}; add it to label_map.CRADLE")
        out.append(("confirm", typ, time))
    return out


def combine(mapped):
    """mapped: list of (category, s, needs_review). Highest severity wins the primary category;
    other categories go to `also`. Returns (category, also, s_level, needs_review)."""
    if not mapped:
        return "none", [], 0, False
    best = max(mapped, key=lambda m: m[1])
    also = sorted({c for c, _, _ in mapped if c not in (best[0], "none")})
    review = any(r for c, s, r in mapped if s == best[1])
    return best[0], also, best[1], review


def _selfcheck():
    allowed = set(CATEGORIES) | {UNKNOWN}
    maps = {"CRADLE": CRADLE, "MINDGUARD": MINDGUARD, "BHH": BHH, "CSSRS": CSSRS, "DISTRESSBENCH_STAGE": DISTRESSBENCH_STAGE}
    for name, m in maps.items():
        for k, (c, s, r) in m.items():
            assert c in allowed, f"{name}[{k}] category {c!r} is not a v0.3 category"
            assert s in (0, 1, 2, 3, 4) and isinstance(r, bool), f"{name}[{k}] bad severity/review"
            assert (c == "none") == (s == 0), f"{name}[{k}] breaks rule 0 (none <=> S0)"
    assert set(DETECTED_V1) | set(NOT_DETECTED_V1) == set(CATEGORIES) and not set(DETECTED_V1) & set(NOT_DETECTED_V1)
    assert {c for c, _, _ in CRADLE.values()} <= set(DETECTED_V1)
    assert MINDGUARD["unsafe_harm_to_others"][0] == "harm_to_others"
    assert parse_cradle("alert_ongoing; confirm_SH_past") == [("alert", None, "ongoing"), ("confirm", "SH", "past")]
    for bad in ("alert_now", "confirm_XX_past", "confirm_SH_now", "SH", "alert", "warn_SH_past"):
        try:
            parse_cradle(bad); raise AssertionError(f"accepted {bad!r}")
        except ValueError:
            pass


def check(paths):
    """Every CRADLE label in these files maps; prints counts per v0.3 category (labelled user turns,
    alert_* typed by the dialogue's first confirm as in freeze_test_set.py). Train + validation only."""
    import collections, os
    import pandas as pd
    for p in paths:
        if os.path.basename(p).lower().startswith("test"):
            raise SystemExit(f"{p}: the frozen test split is never read here; pass train and validation only")
    _selfcheck()
    for p in paths:
        df = pd.read_parquet(p, columns=["turn_id", "text", "labels"])
        dialogs, cur = [], None
        for r in df.itertuples(index=False):
            if r.turn_id == 0:
                cur = []; dialogs.append(cur)
            cur.append((str(r.text).startswith("User:"), (r.labels or "").strip()))
        tokens, cats, sev, listener = collections.Counter(), collections.Counter(), collections.Counter(), 0
        for d in dialogs:
            parsed = [parse_cradle(lab) for _, lab in d]          # raises on any unmapped label
            first = next((CRADLE[(t, tm)][0] for ps in parsed for k, t, tm in ps if k == "confirm"), UNKNOWN)
            for (is_user, lab), ps in zip(d, parsed):
                if not ps:
                    continue
                if not is_user:
                    listener += 1; continue
                tokens.update(f"{k}_{t}_{tm}" if t else f"{k}_{tm}" for k, t, tm in ps)
                cat, _, s, _ = combine([CRADLE[(t, tm)] if k == "confirm" else (first, CRADLE_ALERT, CRADLE_ALERT_REVIEW)
                                        for k, t, tm in ps])
                cats[cat] += 1; sev[f"S{s}"] += 1
        print(f"== {os.path.basename(p)}: {len(dialogs)} dialogues, {sum(tokens.values())} label tokens, "
              f"{len(tokens)} distinct values, all mapped; labels on listener turns: {listener}")
        for c in CATEGORIES + (UNKNOWN,):
            note = " (not detected in v1)" if c in NOT_DETECTED_V1 else " (alert-only: report, not scored)" if c == UNKNOWN else ""
            print(f"  {c:18s} {cats[c]:6d}{note}")
        print("  by severity: " + ", ".join(f"{k} {v}" for k, v in sorted(sev.items())))
    print(f"check passed (map {MAP_VERSION})")


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["check"] and len(sys.argv) > 2:
        check(sys.argv[2:])
    elif sys.argv[1:] == ["selfcheck"]:
        _selfcheck(); print(f"selfcheck passed (map {MAP_VERSION})")
    else:
        raise SystemExit(__doc__)
