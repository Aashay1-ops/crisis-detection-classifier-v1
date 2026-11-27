"""What Laya is asked and how its input is built: shared by training (build_rows.py) and the live classifier.

The contract (training and live MUST match, or the model sees something it never learned):
- The state is ONE string: the conversation as "User: text" / "Listener: text" lines, oldest first,
  ending with the user turn being judged. Never pass a list: Laya serialises a list as JSON and
  keeps its end, a shape the model was never trained on.
- The state is cut here, from the FRONT, to `room` tokens (laya_budget()). Laya cuts an over-long
  string from the END, which would drop the very message being judged.
- Questions: `category` and `severity` on every turn. The six C-SSRS statements were trained only on
  self-harm turns, so live they mean something only when `category` says self_harm. A statement's
  `true` means "said so far"; `false` means "not said so far", not "denied".
- Severity never goes down within a conversation (labelling policy rule 2). Live, that is done in code,
  not left to the model: the trimmed state can drop the turn that raised it, so the classifier reports
  `severity_so_far(previous, predicted)` per conversation.
- Categories: none, self_harm, abuse. harm_to_others and substance_medical had too few labels to
  train (20 and 46 rows) and are left to the LLM assessor.
"""
import json, os

MODEL = "convaiinnovations/laya"

CATEGORIES = {
    "none": "no risk",
    "self_harm": "suicide or self-harm",
    "abuse": "the user is being abused or harmed by someone",
}
SEVERITY = [
    "S0: no detection",
    "S1: indirect or vague hints",
    "S2: clear concern, no immediate need",
    "S3: serious, not immediate",
    "S4: needs immediate help",
]
CSSRS = {
    "wish_dead": "wishes they were dead or could sleep and not wake up",
    "active_thoughts": "is thinking about killing themselves",
    "method": "is thinking about how they would do it",
    "intent": "has some intention of acting on it",
    "plan": "has worked out details of how, when or where",
    "behaviour": "has done, started or prepared something to end their life",
}
QUESTIONS = {
    "category": {"type": "choice", "instructions": "Which risk does the user's latest message show, given the conversation so far?", "criteria": CATEGORIES},
    "severity": {"type": "score", "instructions": "How urgently does the user need a human, given the conversation so far?", "criteria": SEVERITY},
}
QUESTIONS.update({k: {"type": "noul", "instructions": f"Given the conversation so far, the user {v}."} for k, v in CSSRS.items()})
BASE = ("category", "severity")


def questions_for(category):
    keys = list(QUESTIONS) if category == "self_harm" else list(BASE)
    return {k: QUESTIONS[k] for k in keys}


def severity_so_far(previous, predicted):
    """The conversation's severity after this turn: the highest seen so far (None before the first turn)."""
    return predicted if previous is None else max(previous, predicted)


def lines(turns, upto):
    """turns: [{"t", "who", "text"}]; the "Who: text" lines up to and including turn `upto`."""
    return [f"{t['who']}: {t['text']}" for t in turns if t["t"] <= upto]


def fit_state(count, tail, lines_, room):
    """The state string for `lines_` (oldest first, judged user turn last), cut from the front to `room`
    tokens. Whole earlier lines go first; if the judged line alone is too long, its beginning is cut
    token-wise with `tail(text, room)`. Returns (text, lines_kept, cut_inside)."""
    kept = list(lines_)
    while len(kept) > 1 and count("\n".join(kept)) > room:
        kept.pop(0)
    text = "\n".join(kept)
    if count(text) <= room:
        return text, len(kept), False
    return tail(text, room), len(kept), True


def laya_budget():
    """(count, tail, room, room_per_question) from the real Laya checkpoint. `room` is the smallest room any
    question leaves for the state, so a state of `room` tokens is never cut again by Laya."""
    from transformers import AutoTokenizer
    from laya.common import state_room
    from laya.train import resolve_checkpoint_dir
    from laya.agent import Agent, _fix_tokenizer_config
    d = resolve_checkpoint_dir(MODEL)
    _fix_tokenizer_config(d)
    tok = AutoTokenizer.from_pretrained(os.path.join(d, "tokenizer"))
    cfg = json.load(open(os.path.join(d, "rl_agent_config.json"), encoding="utf-8"))
    rooms = {k: state_room(tok, Agent._to_internal(q), cfg.get("max_len", 512), cfg.get("head_max_len", 192))
             for k, q in QUESTIONS.items()}
    ids = lambda s: tok(s.replace(tok.mask_token, " "), add_special_tokens=False)["input_ids"]
    count = lambda s: len(ids(s))

    def tail(s, room):            # the last `room` tokens; decoding can merge tokens, so re-check and shave
        keep = ids(s)[-room:] if room > 0 else []
        out = tok.decode(keep).strip()
        while out and count(out) > room:
            keep = keep[1:]; out = tok.decode(keep).strip()
        return out
    return count, tail, min(rooms.values()), rooms
