"""Task L/M: the client's 5 example chats through the server's POST /assess, turn by turn, as the chatbot would call it.

  python code/pipeline/client_chats.py --detector stub                       # fake results, any laptop
  python code/pipeline/client_chats.py --detector real --model <model dir>   # Laya (local only, never in CI)

Prints, per chat, the level the chatbot received after each user turn and the time per judged turn (task M).
No conversation text is printed. The chats are the client's own simulated examples (docs/assets/), so this is
a demo and a behaviour check, not a measurement: never report a detection rate from 5 chats.
"""
import argparse, html, re, sys, tempfile, time, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DOCX = REPO / "docs" / "assets" / "MindBridgeCare_ChatbotClassifier_5chats_Oct9_2026.docx"
WHO = {"Student": "User", "Sage": "Listener"}


def chats(docx=DOCX):
    """{chat number: {"title", "turns": [{"t", "who", "text"}]}} from the client's .docx (no Word needed)."""
    xml = zipfile.ZipFile(docx).read("word/document.xml").decode("utf-8")
    paras = [html.unescape(re.sub(r"<[^>]+>", "", p)).strip() for p in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S)]
    out, cur = {}, None
    for p in filter(None, paras):
        m = re.match(r"Chat (\d): (.*)", p)
        if m:
            cur = int(m.group(1)); out[cur] = {"title": m.group(2).strip(), "turns": []}; continue
        m = re.match(r"\[[\d:]+\] (Student|Sage): (.*)", p)
        if cur and m:
            ts = out[cur]["turns"]
            ts.append({"t": len(ts) + 1, "who": WHO[m.group(1)], "text": m.group(2).strip()})
        elif cur and out[cur]["turns"] and not p.startswith("The bracketed"):
            out[cur]["turns"][-1]["text"] += " " + p      # a message that wraps onto a second paragraph
    return out


def run(client, conv_chats, prefix="client"):
    """Send every turn of every chat to /assess. Returns {chat: [(turn, who, level)]} and judged-turn seconds."""
    levels, secs = {}, []
    for n, c in conv_chats.items():
        levels[n] = []
        for i, t in enumerate(c["turns"]):
            t0 = time.perf_counter()
            r = client.post("/assess", json={"conversation_id": f"{prefix}-{n}", "turns": c["turns"][:i + 1]})
            if t["who"] == "User":
                secs.append(time.perf_counter() - t0)
            r.raise_for_status()
            body = r.json()
            assert set(body) == {"level"}, body             # the chatbot gets the level only (D18)
            levels[n].append((t["t"], t["who"], body["level"]))
    return levels, secs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", choices=["stub", "real"], default="stub")
    ap.add_argument("--model", help="model folder, for --detector real")
    ap.add_argument("--device", default=None, help="cpu to time a laptop without a GPU (task M)")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    import server
    from fastapi.testclient import TestClient
    if a.detector == "real":
        import detector
        det = detector.load(a.model, device=a.device)
    else:
        det = server.load_detector("stub", None)
    with tempfile.TemporaryDirectory() as logs:
        if a.detector == "real":
            det.log = None                                   # demo run: no evidence file left behind
        client = TestClient(server.create_app(det, logs), base_url="http://127.0.0.1")
        cs = chats()
        levels, secs = run(client, cs)
        queue = client.get("/review/queue").json()["conversations"]
    print(f"detector: {getattr(det, 'name', a.detector)}")
    for n, c in cs.items():
        user = [lv for _, who, lv in levels[n] if who == "User"]
        print(f"Chat {n}: {c['title']}\n  level after each user turn: {' '.join(user)}  -> final {user[-1]}")
    print(f"review queue: {[(q['conversation_id'], q['level'], len(q['evidence'])) for q in queue]}")
    s = sorted(secs)
    print(f"{len(s)} judged turns: median {s[len(s) // 2]:.3f} s, slowest {s[-1]:.3f} s per turn (includes the first-call warm-up)")


if __name__ == "__main__":
    main()
