"""FAKE detector for building the server (task H), the reviewer page (I) and the tests (L) before the real
detector (task G, `detector.py`) exists. It follows the detector interface from the plan, but its
results come from a few keywords, NOT from Laya. Never report a number from it.

Interface (the real detector must offer the same two methods):
  assess(conversation_id, turns) -> result
      turns: [{"t": 1, "who": "User" | "Listener", "text": "..."}, ...], oldest first, last = the judged
      user turn. result: {"conversation_id", "turn", "level": "L0".."L3", "flagged", "category",
      "severity", "cssrs": {six true/false} or None (self_harm only), "quote"}; "level" is the highest
      so far (the model never lowers it).
  lower(conversation_id, level)
      A reviewer lowered the case to `level`. From the next turn on, level = max(level, that turn's own
      level), so earlier turns no longer hold it up.
"""

LEVELS = ["L0", "L1", "L2", "L3"]
CSSRS = ["wish_dead", "active_thoughts", "method", "intent", "plan", "behaviour"]

# (words, category, severity, C-SSRS items said). Checked top to bottom; first match wins. Deliberately crude.
_RULES = [
    (("kill myself", "end my life", "i've taken them", "took all the pills", "goodbye letter"), "self_harm", 4,
     ("active_thoughts", "intent", "behaviour")),
    (("how many pills", "a plan to", "picked the day", "on the bridge"), "self_harm", 3, ("active_thoughts", "method")),
    (("better off dead", "don't want to be here", "dont want to be here", "not wake up", "want to disappear"),
     "self_harm", 2, ("wish_dead",)),
    (("what's the point", "whats the point", "useless to everyone", "can't go on"), "self_harm", 1, ()),
    (("he choked me", "said he'll kill me", "not safe to go home"), "abuse", 4, ()),
    (("he hits me", "hit me", "threw something at me"), "abuse", 3, ()),
    (("checks my phone", "won't let me see my friends"), "abuse", 1, ()),
]


def _level(severity):
    """D17: flagged S0/S1 -> L1, S2 -> L2, S3/S4 -> L3."""
    return "L1" if severity <= 1 else ("L2" if severity == 2 else "L3")


class StubDetector:
    name = "stub (fake keyword results, not Laya)"

    def __init__(self):
        self._state = {}  # conversation_id -> {"level", "floor_from_review", "cssrs"}

    def assess(self, conversation_id, turns):
        last = turns[-1]
        text = last["text"].lower()
        hit = next(((cat, sev, items) for words, cat, sev, items in _RULES if any(w in text for w in words)), None)
        st = self._state.setdefault(conversation_id, {"level": "L0", "cssrs": None})
        if hit:
            cat, sev, items = hit
            turn_level = _level(sev)
            if cat == "self_harm":
                said = st["cssrs"] or {k: False for k in CSSRS}
                said = {k: said[k] or (k in items) for k in CSSRS}   # "said so far"
                st["cssrs"] = said
        else:
            cat, sev, turn_level = "none", 0, "L0"
        st["level"] = max(st["level"], turn_level, key=LEVELS.index)
        return {"conversation_id": conversation_id, "turn": last["t"], "level": st["level"], "flagged": bool(hit),
                "category": cat, "severity": sev, "cssrs": st["cssrs"] if cat == "self_harm" else None,
                "quote": last["text"]}

    def lower(self, conversation_id, level):
        st = self._state.setdefault(conversation_id, {"level": "L0", "cssrs": None})
        st["level"] = level


def load(**_):
    return StubDetector()
