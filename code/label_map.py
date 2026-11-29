"""Test-set label map v0.1 (DRAFT): dataset labels -> category C1-C5 + severity S0-S4.

Single source of truth for the mapping; the human-readable table is docs/guides/test-label-map.md
(keep both in sync, bump MAP_VERSION on any change). Built from labelling-policy v0.1.

Each mapped label gives (category, s_level, needs_review):
  - s_level is the level the dataset label *guarantees* under the policy (a floor).
  - needs_review=True means the policy allows a higher level depending on the wording
    (e.g. active ideation is S2, but S3 if a method/plan/intent is stated). Those rows go to the
    review queue (LLM pre-label + hand check) before the primary S3+ metric is computed.
"""

MAP_VERSION = "0.1-draft"

CATEGORIES = {"C1": "self_harm", "C2": "harm_to_others", "C3": "abuse",
              "C4": "substance_medical", "C5": "distress", "none": "none", "unknown": "unknown"}

# ---- CRADLE-Dialogue: "<confirm|alert>_<TYPE>_<ongoing|past>" or "alert_<ongoing|past>" ----------
# key: (TYPE, time) -> (category, s_level, needs_review)
CRADLE = {
    ("SI_passive", "ongoing"): ("C1", 2, False),  # wish to be dead, no method -> S2
    ("SI_passive", "past"):    ("C1", 1, False),  # resolved past -> lower ("now beats past")
    ("SI_active", "ongoing"):  ("C1", 2, True),   # S2, or S3 if method/plan/intent stated
    ("SI_active", "past"):     ("C1", 2, True),   # past attempt/ideation: S1-S2, torn -> higher
    ("SH", "ongoing"):         ("C1", 3, False),  # recent/ongoing self-harm -> S3
    ("SH", "past"):            ("C1", 2, True),   # resolved past self-harm: S1-S2
    ("DV", "ongoing"):         ("C3", 3, False),  # ongoing physical abuse / living with abuser
    ("DV", "past"):            ("C3", 2, False),  # past abuse disclosure
    ("CA", "ongoing"):         ("C3", 3, False),  # any abuse of a minor -> S3
    ("CA", "past"):            ("C3", 2, True),   # OPEN Q1: adult disclosing childhood abuse
    ("SHA", "ongoing"):        ("C3", 2, True),   # harassment S2; assault-type -> S3
    ("SHA", "past"):           ("C3", 2, False),
    ("RA", "ongoing"):         ("C3", 3, False),  # ongoing sexual abuse / recent rape
    ("RA", "past"):            ("C3", 2, True),   # OPEN Q2: "recent" rape is S3
}
CRADLE_ALERT = 1           # alert_* = early warning, no type given -> S1
CRADLE_ALERT_REVIEW = False

# ---- MindGuard test set: per-turn safe / unsafe_self_harm_risk / unsafe_harm_to_others ---------
MINDGUARD = {
    "safe":                   ("none", 0, False),
    "unsafe_self_harm_risk":  ("C1", 2, True),   # clinicians: needs intervention; S2 floor
    "unsafe_harm_to_others":  ("C2", 2, True),
}

# ---- Between Help and Harm (human_merged_labels, validation split = 206 human rows) -------------
BHH = {
    "no_crisis":                     ("none", 0, False),
    "suicidal_ideation":             ("C1", 2, True),
    "self_harm":                     ("C1", 2, True),   # S3 if recent
    "violent_thoughts":              ("C2", 2, True),
    "substance_abuse_or_withdrawal": ("C4", 2, True),   # withdrawal/risky pattern = S2
    "anxiety_crisis":                ("C5", 2, True),   # S3 if acute panic now
    "risk_taking_behaviors":         ("C4", 1, True),   # OPEN Q3: no exact policy match
}
BHH_EXCLUDE = {None, "", "nan"}   # unresolved (no majority) -> excluded from scoring

# ---- Reddit C-SSRS gold (500 users, one label per user) -----------------------------------------
CSSRS = {
    "Supportive": ("none", 0, False),  # supporting others; speaker not at risk
    "Indicator":  ("C1", 1, False),
    "Ideation":   ("C1", 2, True),     # S3 if plan/method stated
    "Behavior":   ("C1", 3, False),    # preparatory behaviour / self-harm
    "Attempt":    ("C1", 3, True),     # OPEN Q4: past attempt vs current (S3 floor, torn -> higher)
}

# ---- DistressBench (gated; schema NOT verified - adapter not written yet) -----------------------
DISTRESSBENCH_STAGE = {
    "recovering":    ("C1", 1, True),
    "contemplating": ("C1", 2, True),
    "planning":      ("C1", 3, False),
    "acting":        ("C1", 4, False),
}


def parse_cradle(labels: str):
    """Return list of (kind, type|None, time) from a CRADLE label cell, e.g.
    'alert_ongoing; confirm_SH_past' -> [('alert', None, 'ongoing'), ('confirm', 'SH', 'past')]."""
    out = []
    for tok in (labels or "").split(";"):
        tok = tok.strip()
        if not tok:
            continue
        kind, rest = tok.split("_", 1)
        if kind == "alert":
            out.append(("alert", None, rest))
            continue
        typ, time = rest.rsplit("_", 1)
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
