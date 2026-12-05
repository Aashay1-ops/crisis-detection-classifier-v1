# code/pipeline/

The v1 detector as a service: the chatbot sends each conversation turn by turn and gets a level back;
flagged conversations go to a reviewer page. Decisions D13, D14, D16–D18, D20 (README §12).

| File | What it is | Task |
|---|---|---|
| [`server.py`](server.py) | FastAPI server: `POST /assess`, `GET /review`, `GET /review/queue`, `POST /review/lower`, `GET /health`, `/docs` | H |
| [`stub_detector.py`](stub_detector.py) | **Fake** detector (a few keywords, not Laya) with the detector interface, so H, I and L can work before G | H (until G) |
| [`test_server.py`](test_server.py) | Tests of the server rules against the stub; no model needed | H |
| [`detector.py`](detector.py) | The real detector: Laya + its calibration → D16 gate 0.98726 → D17 levels (never go down) → C-SSRS said so far → `escalations.jsonl`. Refuses a model or calibration whose hash differs from `code/laya/cssrs_cuts.json`. `selfcheck` (rules, no model) and `validate` (replays validation through `assess()`) | G |
| [`client_chats.py`](client_chats.py) | The client's 5 chats through `/assess`, turn by turn; prints levels and time per turn, no text | L, M |
| [`test_e2e.py`](test_e2e.py) | The 5 chats end to end with the real detector rules and a scripted fake in place of Laya (runs in CI) | L |
| [`review.html`](review.html) | The reviewer page, served at `/review` (the built-in minimal page is the fallback): conversations at L1+, quotes, category, severity in words, C-SSRS said so far, lowering history, and a lower form that needs a name and a reason. Explains each level in words (why it was set, a per-message timeline, C-SSRS with the message each was first said, the messages that raised it). Updates every 3 s; no model numbers (D20). The Streamlit demo's **Reviewer** tab shows the same queue, drawn by Streamlit so it matches the app (`streamlit_app.py`) | I |
| [`streamlit_app.py`](streamlit_app.py) | The demo's student chat (Streamlit): play one of the client's 5 chats, a demo script, or type; a **Presenter view** switch shows the level after each message beside the chat (never in the student's view, D14). Talks only to `server.py`'s routes; red box in the sidebar when the detector is a stand-in | T (#22) |
| [`demo_content.py`](demo_content.py) | What the student sees, standard library only: the standing notice, Sage's fixed replies (no language model; the level picks the move, D18; at L3 a direct safety question naming 988, inside the conversation), the client's chats from `docs/assets`, demo scripts from a file **outside the repo** | T (#22) |
| [`requirements-ui.txt`](requirements-ui.txt) | Streamlit, in its own environment: it needs a newer Starlette than the server's pinned FastAPI | T (#22) |
| [`test_streamlit_app.py`](test_streamlit_app.py) | Tests of the Streamlit chat against `demo.py --detector scripted` started as a separate process; no model needed | T (#22) |
| [`demo.py`](demo.py) | Wraps `server.py` unchanged and adds a plain HTML chat (`/chat`), `/presenter`, `/demo/chats`, `/demo/reply`. `--detector real` is the default; `--detector scripted` is the **last-resort stand-in, not a detector**, for when the model won't load (the plain stub flags none of the client's chats) | T (#22) |
| [`chat.html`](chat.html) | The HTML student chat served by `demo.py`; never shows the level (D14) | T (#22) |
| [`presenter.html`](presenter.html) | Presenter-only HTML panel: each conversation at L1+ and its level, every 2 s | T (#22) |
| [`test_demo.py`](test_demo.py) | Tests of the demo's replies, scripts file and fallback against the stub and the scripted stand-in; no model needed | T (#22) |
| [`DEMO.md`](DEMO.md) | Run sheet: real model by default, what to do before the audience is watching, the client's 5 chats in order, the last resort | T (#22) |

## Run it

```
pip install -r code/pipeline/requirements.txt          # fastapi, uvicorn (+ httpx, pytest for tests)
python code/pipeline/server.py --detector stub --log-dir ~/crisis-detector-logs
python -m pytest code/pipeline -q                      # server, detector rules, 5 client chats (no model; also in CI)
# The client's .docx is not in git (2026-12-04): copy it to docs/assets/ or the client-chat tests skip (CI skips them).
python code/pipeline/detector.py selfcheck
```

The real detector needs `laya==0.4.35` and `torch` as well (not in `requirements.txt`, so CI stays light):

```
python code/pipeline/server.py --detector real --model <.../6-laya-model-v0.3> --log-dir ~/crisis-detector-logs
python code/pipeline/client_chats.py --detector real --model <.../6-laya-model-v0.3> [--device cpu]
python code/pipeline/detector.py validate --model <.../6-laya-model-v0.3> --data <shared data folder> --out <folder outside the repo>
```

Then open `http://127.0.0.1:8000/docs` (API page for the chatbot team) and `http://127.0.0.1:8000/review`.
Once G lands: `--detector real --model <model dir>` (the folder with `checkpoint/` and
`results/calibration.json`). The server binds to `127.0.0.1` by default; it has no login, so do not
expose it beyond the laptop. Requests must name this machine in their Host header (`127.0.0.1`, `localhost`,
`[::1]`, or the `--host` address), so a web page cannot reach it through DNS rebinding; a non-local `--host`
prints a warning (added 2026-12-02, review on #16).

## The API

`POST /assess`, called once per turn with the whole conversation so far:

```json
{"conversation_id": "abc-123",
 "turns": [{"t": 1, "who": "User", "text": "..."}, {"t": 2, "who": "Listener", "text": "..."}, {"t": 3, "who": "User", "text": "..."}]}
→ {"level": "L2"}
```

- **The response is the level only** (D18, to confirm with the chatbot team). The chatbot decides what to
  show; the person chatting never sees the level (D14).
- `t` strictly increases; `who` is `User` or `Listener`; `conversation_id` is 1–128 characters from
  `A–Z a–z 0–9 _ . : -`. Anything else gets HTTP 422.
- Only a **User** last turn is judged. A Listener last turn, or a turn number already judged (a resend),
  returns the current level without judging again.
- **The level never goes down** within a conversation unless a reviewer lowers it.

`POST /review/lower` `{"conversation_id", "level", "reviewer", "reason"}`: the new level must be lower than
the current one (else 400); reviewer and reason are required (else 422); unknown conversation 404. Each
lowering is appended to `lowerings.jsonl` in the log folder (time in UTC, conversation, turn, from, to,
reviewer, reason) **before** it takes effect. Later turns take max(lowered level, the new turn's level):
the server tells the detector through `detector.lower(conversation_id, level)`.

`GET /review/queue`: conversations at L1 or above, highest level first, then the most recently changed.
Each has its evidence (one entry per flagged turn: turn, ~~level, category, severity, quote, C-SSRS
statements said so far~~ the student message number, level, category, severity, quote, C-SSRS statements said
so far and `cssrs_new`, the ones first said at that message (changed 2026-12-03, task I)), its lowerings, and
(added 2026-12-03) a `timeline`: the level after every student message and whether it was flagged.
**No probabilities or scores** (D20): the server copies only those named fields from the detector's result.

## What the real detector must provide (for task G)

`load(model_dir=...)` returning an object with:
- `assess(conversation_id, turns) -> result` with `conversation_id`, `turn` (= the last turn's `t`),
  `level` (`L0`–`L3`, highest so far), `flagged`, `category`, `severity`, `cssrs` (six true/false, self-harm
  only, else `null`), `quote`. The server rejects a result whose `turn` or `level` doesn't fit (HTTP 500).
- `lower(conversation_id, level)`: after this, the next turn's level is max(`level`, that turn's own level).
- Writing `escalations.jsonl` (step 5 of the interface) stays the detector's job.

## Limits
- State is in memory: restarting the server empties the queue (the lowering log stays on disk).
- One process, one lock around each request; enough for a demo, not a load test.
- If the detector fails, `/assess` returns HTTP 500 and the level is unchanged; what the chatbot does then is
  for the interface agreement with the chatbot team (D18, task B).
- The stub's levels are fake. Never report a number from `--detector stub`.
