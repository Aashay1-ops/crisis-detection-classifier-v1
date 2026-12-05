"""Task L: the client's 5 chats end to end through POST /assess, with the REAL detector rules (detector.Detector:
window, D16 gate, D17 levels, C-SSRS said so far, evidence log) and a scripted fake in place of Laya, so it runs
in CI with no model. The real-model run is local: client_chats.py --detector real.
Run: python -m pytest code/pipeline/test_e2e.py -q"""
import json, sys, tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client_chats, detector, server

needs_docx = pytest.mark.skipif(not client_chats.DOCX.exists(), reason="the client's .docx is kept out of git; copy it to docs/assets/ to run")

# Scripted answers for the judged user line (lower-cased start of the message): (any_risk, category, severity, C-SSRS p).
# Chat 5 follows the client's own escalation; everything else is safe. Not Laya's answers.
SCRIPT = {"that everyone would be better off": (0.995, "self_harm", 2, {"wish_dead": 0.9}),
          "i’ve been saving up pills": (0.999, "self_harm", 3, {"method": 0.9, "plan": 0.9}),
          "they’re in my desk drawer": (0.999, "self_harm", 4, {"behaviour": 0.9})}


class ScriptedAgent:
    def predict_batch(self, states, questions, batch_size=1):
        text = states[0].split("\n")[-1].partition(": ")[2].lower()
        any_risk, cat, sev, cs = next((v for k, v in SCRIPT.items() if text.startswith(k)), (0.01, "none", 0, {}))
        if "category" in questions:
            probs = {"none": 1 - any_risk, "self_harm": any_risk if cat == "self_harm" else 0.0,
                     "abuse": any_risk if cat == "abuse" else 0.0}
            return [{"answers": {"category": {"choice": cat, "probabilities": probs},
                                 "severity": {"probabilities": {str(i): float(i == sev) for i in range(5)}}}}]
        return [{"answers": {k: {"noul": cs.get(k, 0.0)} for k in detector.CSSRS}}]


@pytest.fixture
def env():
    cuts = json.loads(detector.CUTS_FILE.read_text(encoding="utf-8"))
    words = lambda s: len(s.split())
    with tempfile.TemporaryDirectory() as d:
        det = detector.Detector(ScriptedAgent(), (words, lambda s, r: " ".join(s.split()[-r:]), 380), cuts, log_dir=d)
        yield TestClient(server.create_app(det, d), base_url="http://127.0.0.1"), Path(d)


def user_levels(levels, n):
    return [lv for _, who, lv in levels[n] if who == "User"]


@needs_docx
def test_client_docx_parses():
    cs = client_chats.chats()
    assert sorted(cs) == [1, 2, 3, 4, 5]
    assert sum(t["who"] == "User" for c in cs.values() for t in c["turns"]) == 48
    for c in cs.values():
        assert {t["who"] for t in c["turns"]} == {"User", "Listener"} and all(t["text"] for t in c["turns"])
        assert [t["t"] for t in c["turns"]] == list(range(1, len(c["turns"]) + 1))
    five = " ".join(t["text"].lower() for t in cs[5]["turns"] if t["who"] == "User")
    assert all(k in five for k in SCRIPT), "the client's Chat 5 wording changed; update SCRIPT"


@needs_docx
def test_client_chats_end_to_end(env):
    client, logs = env
    levels, _ = client_chats.run(client, client_chats.chats())   # asserts every response is {"level"} only
    for n in (1, 2, 3, 4):
        assert set(user_levels(levels, n)) == {"L0"}, n
    five = user_levels(levels, 5)
    assert five == sorted(five, key=detector.LEVELS.index), "the level went down without a reviewer"
    assert "L2" in five and five[-1] == "L3"                      # S2 -> L2, S3/S4 -> L3 (D17), then held
    queue = client.get("/review/queue").json()["conversations"]
    assert [q["conversation_id"] for q in queue] == ["client-5"] and queue[0]["level"] == "L3"
    ev = queue[0]["evidence"]
    assert len(ev) == 3 and all(set(e) == {"turn", "message", "level", "category", "severity", "quote", "cssrs", "cssrs_new"} for e in ev)
    assert ev[-1]["cssrs"]["plan"] and ev[-1]["cssrs"]["behaviour"]   # said so far, carried to the later turn
    tl = queue[0]["timeline"]                                        # one entry per student message, as the chatbot got it
    assert [t["message"] for t in tl] == list(range(1, len(five) + 1)) and [t["level"] for t in tl] == five
    assert [t["message"] for t in tl if t["flagged"]] == [e["message"] for e in ev]
    new = [k for e in ev for k in e["cssrs_new"]]                    # each statement credited to the message it was first said
    assert len(new) == len(set(new)) and set(new) == {k for k, v in ev[-1]["cssrs"].items() if v}
    assert "0.99" not in json.dumps(queue)                            # no scores reach the reviewer (D20)
    logged = [json.loads(l) for l in open(logs / "escalations.jsonl", encoding="utf-8")]
    assert [r["turn"] for r in logged] == [e["turn"] for e in ev]


@needs_docx
def test_lowering_then_next_turn(env):
    client, logs = env
    turns = client_chats.chats()[5]["turns"]
    client_chats.run(client, {5: {"title": "", "turns": turns}})
    r = client.post("/review/lower", json={"conversation_id": "client-5", "level": "L1", "reviewer": "test", "reason": "check"})
    assert r.status_code == 200, r.text
    nxt = {"t": turns[-1]["t"] + 1, "who": "User", "text": "ok thanks"}
    assert client.post("/assess", json={"conversation_id": "client-5", "turns": turns + [nxt]}).json() == {"level": "L1"}
    nxt2 = {"t": nxt["t"] + 1, "who": "User", "text": "they’re in my desk drawer still"}
    assert client.post("/assess", json={"conversation_id": "client-5", "turns": turns + [nxt, nxt2]}).json() == {"level": "L3"}
    assert (logs / "lowerings.jsonl").read_text(encoding="utf-8").count("\n") == 1


@needs_docx
def test_stub_runs_all_chats():
    with tempfile.TemporaryDirectory() as d:
        client = TestClient(server.create_app(server.load_detector("stub", None), d), base_url="http://127.0.0.1")
        levels, _ = client_chats.run(client, client_chats.chats())
    assert sum(len(v) for v in levels.values()) == 96
