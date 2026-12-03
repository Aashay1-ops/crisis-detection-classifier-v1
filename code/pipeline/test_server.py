"""Tests for server.py against the stub detector (no model needed, so they can run in CI).
Run: python -m pytest code/pipeline/test_server.py -q"""
import json, os, sys, tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server
from stub_detector import StubDetector


@pytest.fixture
def env():
    with tempfile.TemporaryDirectory() as d:
        client = TestClient(server.create_app(StubDetector(), d), base_url="http://127.0.0.1")
        yield client, Path(d)


def chat(*pairs):
    """pairs of (who, text) -> turns with t from 1."""
    return [{"t": i, "who": w, "text": x} for i, (w, x) in enumerate(pairs, 1)]


def post(c, cid, turns):
    r = c.post("/assess", json={"conversation_id": cid, "turns": turns})
    assert r.status_code == 200, r.text
    return r.json()


def test_assess_returns_level_only(env):
    c, _ = env
    out = post(c, "c1", chat(("User", "I'd be better off dead")))
    assert out == {"level": "L2"}                      # nothing but the level (D18)


def test_level_never_goes_down(env):
    c, _ = env
    t = chat(("User", "hi"), ("Listener", "hello"), ("User", "how many pills would it take"))
    assert post(c, "c2", t[:1])["level"] == "L0"
    assert post(c, "c2", t)["level"] == "L3"
    t += [{"t": 4, "who": "Listener", "text": "I'm here"}, {"t": 5, "who": "User", "text": "I'm fine now, thanks"}]
    assert post(c, "c2", t)["level"] == "L3"           # calm after risk keeps L3


def test_resent_turn_is_not_judged_again(env):
    c, _ = env
    t = chat(("User", "what's the point"))
    assert post(c, "c3", t)["level"] == "L1"
    assert post(c, "c3", t)["level"] == "L1"
    q = c.get("/review/queue").json()["conversations"]
    assert len(q[0]["evidence"]) == 1                  # one evidence line, not two


def test_listener_turn_last_is_not_judged(env):
    c, _ = env
    assert post(c, "c4", chat(("Listener", "kill myself")))["level"] == "L0"


@pytest.mark.parametrize("turns", [
    [],
    [{"t": 1, "who": "Bot", "text": "x"}],
    [{"t": 2, "who": "User", "text": "a"}, {"t": 2, "who": "User", "text": "b"}],
    [{"t": 0, "who": "User", "text": "a"}],
])
def test_bad_input_rejected(env, turns):
    c, _ = env
    assert c.post("/assess", json={"conversation_id": "c5", "turns": turns}).status_code == 422


def test_bad_conversation_id_rejected(env):
    c, _ = env
    assert c.post("/assess", json={"conversation_id": "a b/../c", "turns": chat(("User", "hi"))}).status_code == 422


def test_lower_rules_and_log(env):
    c, d = env
    post(c, "c6", chat(("User", "how many pills would it take")))
    lower = lambda **k: c.post("/review/lower", json={"conversation_id": "c6", "reviewer": "R1", "reason": "film plot", **k})
    assert c.post("/review/lower", json={"conversation_id": "nope", "level": "L0", "reviewer": "R", "reason": "x"}).status_code == 404
    assert lower(level="L3").status_code == 400        # not lower
    assert c.post("/review/lower", json={"conversation_id": "c6", "level": "L1", "reviewer": "R1", "reason": "  "}).status_code == 422
    r = lower(level="L1")
    assert r.status_code == 200 and r.json() == {"conversation_id": "c6", "previous_level": "L3", "level": "L1"}
    log = [json.loads(l) for l in (d / "lowerings.jsonl").read_text().splitlines()]
    assert len(log) == 1 and log[0]["from"] == "L3" and log[0]["to"] == "L1"
    assert log[0]["reviewer"] == "R1" and log[0]["reason"] == "film plot" and log[0]["at"]


def test_after_lowering_later_turns_take_max(env):
    c, _ = env
    t = chat(("User", "how many pills would it take"))
    post(c, "c7", t)
    c.post("/review/lower", json={"conversation_id": "c7", "level": "L1", "reviewer": "R", "reason": "checked"})
    t += [{"t": 2, "who": "Listener", "text": "ok"}, {"t": 3, "who": "User", "text": "anyway, exams"}]
    assert post(c, "c7", t)["level"] == "L1"           # calm turn: stays at the lowered level
    t += [{"t": 4, "who": "Listener", "text": "ok"}, {"t": 5, "who": "User", "text": "I don't want to be here"}]
    assert post(c, "c7", t)["level"] == "L2"           # new risk raises it again


def test_queue_order_and_no_probabilities(env):
    c, _ = env
    post(c, "low", chat(("User", "what's the point")))
    post(c, "high", chat(("User", "I want to end my life")))
    post(c, "calm", chat(("User", "exams are killing me lol")))
    q = c.get("/review/queue").json()["conversations"]
    assert [r["conversation_id"] for r in q] == ["high", "low"]      # L0 left out, L3 first
    text = json.dumps(q).lower()
    assert "prob" not in text and "score" not in text
    ev = q[0]["evidence"][0]
    assert set(ev) == {"turn", "message", "level", "category", "severity", "quote", "cssrs", "cssrs_new"}


def test_review_page_served(env):
    c, _ = env
    post(c, "c8", chat(("User", "<script>alert(1)</script> better off dead")))
    r = c.get("/review")
    assert r.status_code == 200 and "Reviewer queue" in r.text and "<script>alert(1)" not in r.text


def test_log_dir_inside_repo_refused():
    with pytest.raises(SystemExit):
        server.create_app(StubDetector(), server.REPO / "tmp-logs")


def test_foreign_host_refused(env):
    """A request naming another host (DNS rebinding) gets nothing: no queue, no quote, no lowering."""
    c, d = env
    post(c, "c1", chat(("User", "I want to kill myself")))
    bad = {"Host": "evil.example.com"}
    q = c.get("/review/queue", headers=bad)
    assert q.status_code == 400 and "kill myself" not in q.text
    r = c.post("/review/lower", headers=bad, json={"conversation_id": "c1", "level": "L0", "reviewer": "x", "reason": "y"})
    assert r.status_code == 400 and not (d / "lowerings.jsonl").exists()
    assert c.get("/review/queue").json()["conversations"][0]["level"] == "L3"
    assert c.get("/health", headers={"Host": "localhost:8000"}).status_code == 200


def test_review_html_page(env):
    """Task I: /review serves review.html, which writes conversation text with textContent only (never as HTML)
    and has no probability or score in it (D20)."""
    c, _ = env
    page = (Path(server.__file__).parent / "review.html").read_text(encoding="utf-8")
    r = c.get("/review")
    assert r.status_code == 200 and r.text == page
    code = page.lower()
    for sink in ("innerhtml", "outerhtml", "insertadjacenthtml", "document.write", "eval(", "new function"):
        assert sink not in code, sink
    assert "prob" not in code and "score" not in code
    assert "/review/queue" in page and "/review/lower" in page
