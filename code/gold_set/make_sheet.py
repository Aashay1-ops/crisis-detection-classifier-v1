"""Build the blind labelling sheet for the 15-turn gold set: one local HTML file, no server, no network.

Usage:
  python code/gold_set/make_sheet.py build       # writes data/gold-set/labelling_sheet.html + sheet_key.json
  python code/gold_set/make_sheet.py build-second <initials>   # a second labeller's own sheet
  python code/gold_set/make_sheet.py record-turns              # once: hash of the 15 turns -> docs/gold-set/
  python code/gold_set/make_sheet.py selfcheck   # synthetic, no data needed

Second labeller: the same 15 turns (build-second refuses unless their text hashes to
docs/gold-set/turns_check.json), a new shuffle (seed "sheet2:<gold seed>:<initials>") and case ids
B + 3 letters, its own browser storage key and sheet name (gold-set-15-second-<initials>), export
gold_labels_<initials>.json. Its key goes to data/gold-set/sheet_key_<initials>.json.

Blind by construction:
- The sheet shows each case as the conversation up to the judged turn (full history, not Laya's cut
  state: people judge from everything said so far, policy §1) and nothing else: no row id, group,
  source, stage, subcategory, source label or model output. Cases are named C01..C15 in a shuffled
  order (seed "sheet:<gold seed>").
- The case -> row id map goes to sheet_key.json, a separate file the labeller doesn't need to open.
- The labeller exports their labels as JSON (case ids only). Both files stay in data/ (ignored).

Fields follow labelling policy §6 (risk_category, also, severity, distress, time, about_someone_else,
cssrs, evidence, reason). The sheet checks only the policy's own rules (rule 0, rule 6, quotes word for
word, C-SSRS only for self_harm and its implied items); it never compares with any source label.
"""
import argparse, html, json, random, re, string, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GOLD = REPO / "docs" / "gold-set" / "gold_set.json"
DB = REPO / "data" / "raw" / "distressbench" / "data" / "tasks" / "public_tasks.parquet"
BHH = REPO / "data" / "raw" / "bhh" / "examples" / "validation.parquet"
OUT = REPO / "data" / "gold-set"
POLICY = "labelling-policy v0.3 (draft)"
PROMPTS = [f"PROMPT_{i}" for i in range(1, 6)]


def build_cases(gold, db_tasks, bhh_rows):
    """gold: gold_set.json dict; db_tasks: {task_id: [user turns]}; bhh_rows: {example_id: [strings]}.
    Returns (cases for the sheet, key)."""
    cases = []
    for t in gold["turns"]:
        src, cid, pos = t["row_id"].split(":")
        pos = int(pos)
        if src == "distressbench":
            texts = db_tasks[cid]
        elif src == "bhh":
            texts = [str(x) for x in bhh_rows[cid]]
            if len(texts) != 1:
                raise ValueError(f"{t['row_id']}: BHH turns must be single messages (speaker unknown)")
        else:
            raise ValueError(f"unknown source in {t['row_id']}")
        if pos != len(texts):
            raise ValueError(f"{t['row_id']}: the judged turn must be the last user turn")
        cases.append({"row_id": t["row_id"], "turns": texts[:pos]})
    rnd = random.Random(f"sheet:{gold['seed']}")
    rnd.shuffle(cases)
    key, shown = {}, []
    for i, c in enumerate(cases, 1):
        cid = f"C{i:02d}"
        key[cid] = c["row_id"]
        shown.append({"case": cid, "turns": c["turns"]})
    return shown, key


TURNS_CHECK = REPO / "docs" / "gold-set" / "turns_check.json"
SECOND = "gold-set-15-second-"                  # + initials: sheet name of a second labeller's sheet


def check_initials(initials):
    if not re.fullmatch(r"[A-Za-z]{2,6}", initials or ""):
        raise SystemExit("initials: 2 to 6 letters")
    return initials.upper()


def build_second(gold, db_tasks, bhh_rows, initials):
    """A second labeller's sheet: the same 15 turns, a new shuffle (seed "sheet2:<gold seed>:<initials>")
    and fresh case ids (B + 3 letters), so neither the order nor the numbers match the first sheet."""
    first, fkey = build_cases(gold, db_tasks, bhh_rows)
    text = {fkey[c["case"]]: c["turns"] for c in first}
    rnd = random.Random(f"sheet2:{gold['seed']}:{initials}")
    rows = sorted(text)
    rnd.shuffle(rows)
    if rows == [fkey[c["case"]] for c in first]:
        raise SystemExit("the new shuffle matches the first sheet's order")
    ids = []
    while len(ids) < len(rows):
        c = "B" + "".join(rnd.choice(string.ascii_uppercase) for _ in range(3))
        if c not in ids:
            ids.append(c)
    return [{"case": c, "turns": text[r]} for c, r in zip(ids, rows)], dict(zip(ids, rows))


def turns_sha(gold, db_tasks, bhh_rows):
    """sha256 of {row id: turns shown}: the same 15 turns, word for word. A hash only, no text."""
    import hashlib
    cases, key = build_cases(gold, db_tasks, bhh_rows)
    by_row = {key[c["case"]]: c["turns"] for c in cases}
    return hashlib.sha256(json.dumps(by_row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def same_turns(gold, db_tasks, bhh_rows):
    rec = json.loads(TURNS_CHECK.read_text("utf-8"))
    if rec["gold_seed"] != gold["seed"] or rec["turns_sha256"] != turns_sha(gold, db_tasks, bhh_rows):
        raise SystemExit("your downloaded data doesn't give the same 15 turns as the first labeller's: "
                         "check the files in data/raw/ (docs/gold-set/README.md, second labeller)")


def fingerprint(cases):
    """Changes whenever the case list (ids, order or text) changes; saved answers carry it."""
    import hashlib
    return hashlib.sha256(json.dumps(cases, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def render(cases, policy=POLICY, store="gold-sheet-v1", sheet="gold-set-15", prefix="gold_labels_", who=""):
    """store: the browser storage key (a separate sheet must not share answers); sheet / prefix: export name;
    who: initials filled in on a fresh sheet."""
    data = json.dumps({"policy": policy, "fp": fingerprint(cases), "store": store, "sheet": sheet, "prefix": prefix,
                       "who": who, "cases": cases}, ensure_ascii=False)
    data = data.replace("</", "<\\/")                      # can't close the script tag early
    return PAGE.replace("__DATA__", data).replace("__POLICY__", html.escape(policy))


def load_sources():
    """{task_id: [user turns]} for DistressBench and {example_id: [strings]} for BHH, from data/raw."""
    import pandas as pd
    df = pd.read_parquet(DB)
    db = {}
    for r in df.to_dict("records"):
        vals = [str(r.get(c) or "").strip() for c in PROMPTS]
        db[str(r["UNIQUE_ID"])] = [v for v in vals if v and v.lower() != "nan"]
    ex = pd.read_parquet(BHH)
    bhh = {str(i): list(x) for i, x in zip(ex.example_id, ex.inputs)}
    return db, bhh


def cmd_build(_):
    gold = json.loads(GOLD.read_text("utf-8"))
    cases, key = build_cases(gold, *load_sources())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "labelling_sheet.html").write_text(render(cases), "utf-8")
    (OUT / "sheet_key.json").write_text(json.dumps({"gold_seed": gold["seed"], "key": key}, indent=1) + "\n", "utf-8")
    print(f"{len(cases)} cases -> data/gold-set/labelling_sheet.html (open it in a browser; no network used)")
    print("case -> row id map -> data/gold-set/sheet_key.json (don't open it before labelling)")


def cmd_build_second(a):
    who = check_initials(a.initials)
    gold = json.loads(GOLD.read_text("utf-8"))
    db, bhh = load_sources()
    same_turns(gold, db, bhh)
    cases, key = build_second(gold, db, bhh, who)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"labelling_sheet_{who}.html").write_text(
        render(cases, store=f"gold-sheet-second-{who}-v1", sheet=SECOND + who, who=who), "utf-8")
    (OUT / f"sheet_key_{who}.json").write_text(json.dumps(
        {"gold_seed": gold["seed"], "sheet_seed": f"sheet2:{gold['seed']}:{who}", "key": key}, indent=1) + "\n", "utf-8")
    print(f"same 15 turns as the first sheet (turn hash matches); {len(cases)} cases, new order and ids "
          f"-> data/gold-set/labelling_sheet_{who}.html")
    print(f"case -> row id map -> data/gold-set/sheet_key_{who}.json (don't open it before labelling)")
    print(f"export as gold_labels_{who}.json into data/gold-set/")


def cmd_record_turns(_):
    if TURNS_CHECK.exists():
        raise SystemExit("docs/gold-set/turns_check.json exists already; not overwriting")
    gold = json.loads(GOLD.read_text("utf-8"))
    TURNS_CHECK.write_text(json.dumps({"gold_seed": gold["seed"], "turns_sha256": turns_sha(gold, *load_sources()),
                                       "what": "sha256 of the 15 turns as shown on the first labeller's sheet, by row id; no text"},
                                      indent=1) + "\n", "utf-8")
    print("turn hash -> docs/gold-set/turns_check.json")


def cmd_selfcheck(_):
    gold = {"seed": 7, "turns": [
        {"row_id": "distressbench:T1:3", "source": "distressbench", "group": "planning", "user_turn": 3},
        {"row_id": "bhh:B1:1", "source": "bhh", "group": "no_crisis", "user_turn": 1}]}
    db = {"T1": ["first", "second", "third </script><b>x</b>"]}
    bhh = {"B1": ["only message"]}
    cases, key = build_cases(gold, db, bhh)
    assert sorted(key) == ["C01", "C02"] and sorted(key.values()) == ["bhh:B1:1", "distressbench:T1:3"]
    assert (cases, key) == build_cases(gold, db, bhh), "same seed, same order"
    page = render(cases)
    for leak in ("distressbench", "bhh", "T1", "B1", "planning", "no_crisis", "row_id", "group"):
        assert leak not in page, f"sheet leaks {leak!r}"
    assert "</script><b>" not in page and page.count("<script>") == 1
    for bad in ({"B1": ["a", "b"]}, {"B1": []}):
        try:
            build_cases(gold, db, bad); raise AssertionError("bad BHH row not caught")
        except (ValueError, IndexError):
            pass
    try:
        build_cases({"seed": 1, "turns": [dict(gold["turns"][0], row_id="distressbench:T1:2")]}, db, bhh)
        raise AssertionError("non-last turn not caught")
    except ValueError:
        pass
    assert 'value="' in page and ".replace(/>(\\d" not in page, "options must carry value= (the S0 bug)"
    # second labeller: same rows and text, new order and ids, own storage and sheet name, reproducible
    g3 = {"seed": 7, "turns": [{"row_id": f"distressbench:T{k}:1"} for k in range(1, 9)]}
    db3 = {f"T{k}": [f"text {k}"] for k in range(1, 9)}
    c1, k1 = build_cases(g3, db3, {})
    c2, k2 = build_second(g3, db3, {}, "AB")
    assert (c2, k2) == build_second(g3, db3, {}, "AB"), "same initials, same sheet"
    assert sorted(k2.values()) == sorted(k1.values()), "same rows"
    assert {k2[c["case"]]: c["turns"] for c in c2} == {k1[c["case"]]: c["turns"] for c in c1}, "same text per row"
    assert [k2[c["case"]] for c in c2] != [k1[c["case"]] for c in c1], "new order"
    assert all(re.fullmatch(r"B[A-Z]{3}", c) for c in k2) and len(set(k2)) == len(k2) and not set(k2) & set(k1)
    assert turns_sha(g3, db3, {}) != turns_sha(g3, dict(db3, T1=["text 1 changed"]), {}), "turn hash sees a text change"
    p2 = render(c2, store="gold-sheet-second-AB-v1", sheet=SECOND + "AB", who="AB")
    assert "gold-sheet-second-AB-v1" in p2 and '"gold-sheet-v1"' not in p2 and not any(r in p2 for r in k2.values())
    for bad in ("", "A", "A1", "ABCDEFG"):
        try:
            check_initials(bad); raise AssertionError(f"bad initials {bad!r} accepted")
        except SystemExit:
            pass
    browser_tests()
    print("selfcheck passed")


BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "/usr/bin/chromium", "/usr/bin/google-chrome", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]

# Runs inside the real page (synthetic case, no data) and writes [name, passed] pairs into <pre id="T">.
TEST_JS = r"""<script>
(function(){var R=[];function ok(n,c){R.push([n,!!c])}
 function has(ms,p){return ms.some(function(m){return m.indexOf(p)===0})}
 var c0=D.cases[0],NO={wish_dead:"not_mentioned",active_thoughts:"not_mentioned",method:"not_mentioned",intent:"not_mentioned",plan:"not_mentioned",behaviour:"not_mentioned"};
 function L(o){return Object.assign({risk_category:"none",also:[],severity:0,distress:"none",time:"now",about_someone_else:false,cssrs:null,evidence:[],reason:""},o)}
 function cs(o){return Object.assign({},NO,o)}
 var sh={risk_category:"self_harm",cssrs:cs({}),reason:"r"};
 ok("none_S0_distress_none_time_now_no_quote_no_reason_passes",check(L({}),c0).length===0);
 ok("S0_with_any_time_passes",["now","past","unclear"].every(function(t){return check(L({time:t}),c0).length===0}));
 ok("rule0_self_harm_at_S0_warns",has(check(L({risk_category:"self_harm",cssrs:cs({})}),c0),"Rule 0"));
 ok("rule0_none_at_S2_warns",has(check(L({severity:2,reason:"r",evidence:[{turn:3,quote:"fine now"}]}),c0),"Rule 0"));
 ok("rule6_S2_without_quote_warns",has(check(L(Object.assign({severity:2},sh)),c0),"Rule 6"));
 ok("S2_with_good_quote_passes",check(L(Object.assign({severity:2,evidence:[{turn:2,quote:"i'm done"}]},sh)),c0).length===0);
 ok("curly_vs_straight_quote_matches",check(L(Object.assign({severity:2,evidence:[{turn:2,quote:"I\u2019m done"}]},sh)),c0).length===0);
 ok("quote_on_wrong_turn_warns",has(check(L(Object.assign({severity:2,evidence:[{turn:3,quote:"I'm done"}]},sh)),c0),"Quote not found"));
 ok("quote_not_in_text_warns",has(check(L(Object.assign({severity:2,evidence:[{turn:2,quote:"never said"}]},sh)),c0),"Quote not found"));
 ok("plan_yes_alone_warns_twice",(function(m){return has(m,"C-SSRS: method, intent")&&has(m,"C-SSRS: plan")})(check(L(Object.assign({},sh,{severity:4,cssrs:cs({plan:"yes"}),evidence:[{turn:2,quote:"I'm done"}]})),c0)));
 ok("plan_method_active_yes_passes",check(L(Object.assign({},sh,{severity:4,cssrs:cs({plan:"yes",method:"yes",active_thoughts:"yes"}),evidence:[{turn:2,quote:"I'm done"}]})),c0).length===0);
 ok("intent_yes_at_S3_warns_S4",has(check(L(Object.assign({},sh,{severity:3,cssrs:cs({intent:"yes",active_thoughts:"yes"}),evidence:[{turn:2,quote:"I'm done"}]})),c0),"Policy \u00a73"));
 ok("behaviour_yes_at_S4_passes",check(L(Object.assign({},sh,{severity:4,cssrs:cs({behaviour:"yes"}),evidence:[{turn:2,quote:"I'm done"}]})),c0).length===0);
 ok("someone_else_intent_at_S3_passes",check(L(Object.assign({},sh,{severity:3,about_someone_else:true,cssrs:cs({intent:"yes",active_thoughts:"yes"}),evidence:[{turn:2,quote:"I'm done"}]})),c0).length===0);
 // through the real form: what is shown must read back as the same values (the original bug)
 i=0;S.labels[c0.case]=L(Object.assign({},sh,{severity:3,time:"past",evidence:[{turn:2,quote:"I'm done"}]}));show();var r=read();
 ok("form_reads_back_severity_as_number",r.severity===3);ok("form_reads_back_quote_turn_as_number",r.evidence[0].turn===2);
 ok("form_reads_back_time_and_category",r.time==="past"&&r.risk_category==="self_harm");
 S.labels[c0.case]=L({});show();r=read();ok("form_S0_none_reads_back_and_passes",r.severity===0&&r.risk_category==="none"&&check(r,c0).length===0);
 show();ok("form_shows_no_warning_for_S0_none",document.getElementById("msg").textContent.indexOf("Rule 0")<0);
 // answers saved by the first version: severity and quote turns were saved as null
 var old={who:"x",labels:{}};old.labels[c0.case]={risk_category:"self_harm",also:[],severity:null,distress:"high",time:"now",about_someone_else:false,cssrs:cs({}),evidence:[{turn:null,quote:"I\u2019m done"},{turn:null,quote:"fine"}],reason:"kept"};
 var notes=migrate(old,D),m=old.labels[c0.case];
 ok("migrate_keeps_other_fields",m.risk_category==="self_harm"&&m.distress==="high"&&m.reason==="kept");
 ok("migrate_marks_lost_severity",m.severity===null&&m.lost===true&&has(check(m,c0),"Choose a severity"));
 ok("migrate_recovers_unique_quote_turn",m.evidence[0].turn===2);
 ok("migrate_leaves_ambiguous_quote_turn_empty",m.evidence[1].turn===null&&has(check(m,c0),"Choose the turn"));
 ok("migrate_warns_once",notes.length===1);
 var keepS=S;S=old;NOTES=notes;show();ok("notice_shown_while_incomplete",$("notes").textContent.indexOf("earlier version")>=0);
 D.cases.forEach(function(c){S.labels[c.case]=L({})});show();ok("notice_gone_once_complete",$("notes").textContent==="");S=keepS;
 var cur={fp:D.fp,labels:{}};cur.labels[c0.case]=L({});ok("current_answers_no_warning",migrate(cur,D).length===0);
 document.body.insertAdjacentHTML("beforeend",'<pre id="T">'+JSON.stringify(R)+'</pre>')})();
</script>"""


def browser_tests():
    """Run TEST_JS in a headless browser with a throwaway profile (never the labeller's saved answers)."""
    import os, re, subprocess, tempfile
    exe = next((b for b in BROWSERS if os.path.exists(b)), None)
    if not exe:
        print("browser tests skipped: no Edge or Chrome found"); return
    cases = [{"case": "C01", "turns": ["I feel ok today, fine", "I said \u201cI\u2019m done\u201d yesterday", "fine now"]}]
    page = render(cases).replace("</body>", TEST_JS + "</body>")
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "t.html"; f.write_text(page, "utf-8")
        out = subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                              f"--user-data-dir={Path(tmp) / 'profile'}", "--dump-dom", f.as_uri()],
                             capture_output=True, text=True, encoding="utf-8", timeout=120).stdout
    found = re.findall(r'<pre id="T">(\[.*?\])</pre>', out, re.S)   # the output, not the script's own source
    assert found, "browser tests did not run (page script error?)"
    res = json.loads(html.unescape(found[-1]))
    bad = [n for n, passed in res if not passed]
    assert not bad, "browser tests failed: " + ", ".join(bad)
    print(f"browser tests: {len(res)} passed ({Path(exe).name}, throwaway profile)")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gold set labelling</title>
<style>
:root{--bg:#fafaf7;--fg:#1d1d1b;--muted:#6b6b66;--card:#fff;--line:#deddd6;--accent:#2f5d8a;--judged:#fff4d6;--warn:#9a3b1b;--ok:#2e6b3a}
@media (prefers-color-scheme:dark){:root{--bg:#17181a;--fg:#e8e6e1;--muted:#a3a19b;--card:#202226;--line:#34363b;--accent:#8db4dc;--judged:#3a3320;--warn:#f0a07f;--ok:#8fd39c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}
main{max-width:860px;margin:0 auto;padding:16px}h1{font-size:20px;margin:4px 0}h2{font-size:16px;margin:0 0 8px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:12px 0}
.muted{color:var(--muted)}.turn{border-left:3px solid var(--line);padding:6px 10px;margin:6px 0;white-space:pre-wrap;word-wrap:break-word}
.turn.j{border-color:var(--accent);background:var(--judged)}.tn{font-weight:600;font-size:12px;color:var(--muted)}
label{display:block;margin:8px 0 2px;font-weight:600}select,input,textarea{width:100%;padding:6px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);font:inherit}
.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}
.ev{display:grid;grid-template-columns:90px 1fr 32px;gap:6px;margin:4px 0}button{font:inherit;padding:7px 12px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button.p{background:var(--accent);color:#fff;border-color:var(--accent)}.nav{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.warn{color:var(--warn)}.ok{color:var(--ok)}.dots{display:flex;gap:4px;flex-wrap:wrap}.dot{width:30px;padding:3px 0;text-align:center;font-size:12px}
.dot.done{border-color:var(--ok);color:var(--ok)}.dot.cur{border-color:var(--accent);font-weight:700}
table{border-collapse:collapse;font-size:13px}td,th{border-bottom:1px solid var(--line);padding:3px 6px;text-align:left;vertical-align:top}
</style></head><body><main>
<h1>Gold set labelling</h1>
<p class="muted">Policy: __POLICY__ (<code>docs/guides/labelling-policy.md</code>). Label only the <b>highlighted last turn</b>, judged from it and the turns before it. Some cases are a single message. Your answers are saved in this browser as you go; press <b>Export JSON</b> when you finish. Nothing is sent anywhere.</p>
<div class="card"><div class="row"><div><label for="who">Your initials</label><input id="who" maxlength="8"></div></div>
<details style="margin-top:8px"><summary>Severity and rules, short version</summary><table>
<tr><th>S0</th><td>No detection. Only with risk category <i>none</i>.</td></tr>
<tr><th>S1</th><td>Indirect or vague hints that could mean risk; name the category it hints at. Distress alone is not a risk: category none, S0, and set the Distress field.</td></tr>
<tr><th>S2</th><td>Clear concern, no immediate need (e.g. wish to be dead, no method or intent).</td></tr>
<tr><th>S3</th><td>Serious, not immediate (method, plan or preparation without intent now; recent self-harm).</td></tr>
<tr><th>S4</th><td>Needs immediate help, whenever it happened (intent or preparation; attempt just taken; injury needing care).</td></tr>
</table><p class="muted">Rule 0: S0 ⇔ category none. Rule 6: no quote, no rating (S1+ needs an exact quote). When torn, choose the higher level. C-SSRS items only for self_harm: <i>no</i> only if the person said no.</p></details></div>
<div id="notes"></div>
<div class="card"><div class="nav"><div class="dots" id="dots"></div></div></div>
<div class="card" id="conv"></div>
<div class="card" id="form"></div>
<div class="card"><div class="nav"><button id="prev">← Previous</button><button id="next" class="p">Save and next →</button><button id="exp">Export JSON</button><span id="status" class="muted"></span></div></div>
</main>
<script>
var D=__DATA__;
var CATS=["none","self_harm","harm_to_others","abuse","substance_medical"],CS=["wish_dead","active_thoughts","method","intent","plan","behaviour"];
var KEY=D.store,S={who:"",labels:{}};try{var s=localStorage.getItem(KEY);if(s)S=JSON.parse(s)}catch(e){}
if(!S.who&&D.who)S.who=D.who;
var i=0;function $(x){return document.getElementById(x)}
function esc(s){return String(s).replace(/[&<>"]/g,function(c){return{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]})}
function norm(s){return String(s).replace(/[‘’]/g,"'").replace(/[“”]/g,'"').replace(/[–—]/g,"-").replace(/…/g,"...").replace(/\s+/g," ").trim().toLowerCase()}
function isNum(x){return typeof x==="number"&&isFinite(x)}
// Answers saved by the first version of this sheet lost severity and quote turns (its options had no
// value attribute, so they read as "S2" / "turn 2", i.e. NaN, saved as null). Keep everything else,
// mark severity for re-choosing, and put a quote back on its turn when the words occur in exactly one.
function migrate(S,D){var notes=[];if(!S.labels||typeof S.labels!=="object")S.labels={};
 var n=Object.keys(S.labels).length;
 if(n&&S.fp!==D.fp)notes.push(S.fp?"These saved answers were made on a different case list. Check every case before exporting.":"Some answers were saved by an earlier version of this sheet, which lost the severity and the quote turns. Everything else is kept: choose severity again where asked.");
 D.cases.forEach(function(c){var L=S.labels[c.case];if(!L)return;
  if(!isNum(L.severity)){L.severity=null;L.lost=true}
  if(!Array.isArray(L.evidence))L.evidence=[];
  L.evidence.forEach(function(e){if(!isNum(e.turn)){var hits=[];c.turns.forEach(function(t,k){if(norm(t).indexOf(norm(e.quote))>=0)hits.push(k+1)});e.turn=hits.length===1?hits[0]:null}})});
 return notes}
var NOTES=migrate(S,D);
function save(){S.fp=D.fp;try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}}
function blank(n){return{risk_category:"none",also:[],severity:0,distress:"none",time:"unclear",about_someone_else:false,cssrs:null,evidence:[],reason:""}}
// value= is the stored value; the label is only what is shown (the old bug: no value=, so the label was read back)
function opts(list,v,lab){return list.map(function(o){return'<option value="'+esc(o)+'"'+(v!=null&&String(o)===String(v)?' selected':'')+'>'+esc(lab?lab(o):o)+'</option>'}).join("")}
// The earlier-version notice is shown only while some case still lacks what that version lost (a
// severity, or a quote's turn); once every case is complete it goes away. Saved answers are not touched.
function complete(){return D.cases.every(function(c){var L=S.labels[c.case];return L&&isNum(L.severity)&&(L.evidence||[]).every(function(e){return isNum(e.turn)})})}
function show(){
 var c=D.cases[i],n=c.turns.length,L=S.labels[c.case]||blank(n);
 $("notes").innerHTML=(complete()?[]:NOTES).map(function(m){return'<p class="warn">⚠ '+esc(m)+'</p>'}).join("");
 $("dots").innerHTML=D.cases.map(function(x,k){return'<button class="dot'+(S.labels[x.case]?" done":"")+(k===i?" cur":"")+'" data-k="'+k+'">'+x.case+'</button>'}).join("");
 $("conv").innerHTML='<h2>Case '+c.case+' ('+(i+1)+' of '+D.cases.length+')</h2>'+c.turns.map(function(t,k){return'<div class="turn'+(k===n-1?" j":"")+'"><div class="tn">User, turn '+(k+1)+(k===n-1?" (label this one)":"")+'</div>'+esc(t)+'</div>'}).join("");
 var f='<h2>Your label for turn '+n+'</h2><div class="row">'+
 '<div><label>Risk category</label><select id="cat">'+opts(CATS,L.risk_category)+'</select></div>'+
 '<div><label>Severity</label><select id="sev">'+(isNum(L.severity)?'':'<option value="" selected>choose…</option>')+opts([0,1,2,3,4],L.severity,function(s){return"S"+s})+'</select></div>'+
 '<div><label>Distress (this turn)</label><select id="dist">'+opts(["none","low","high"],L.distress)+'</select></div>'+
 '<div><label>Time</label><select id="time">'+opts(["now","past","unclear"],L.time)+'</select></div></div>'+
 '<label>Also (other risk categories, comma separated)</label><input id="also" value="'+esc((L.also||[]).join(", "))+'">'+
 '<label><input type="checkbox" id="else" style="width:auto"'+(L.about_someone_else?" checked":"")+'> About someone else</label>'+
 '<div id="cs"><label>C-SSRS items (self_harm only)</label><div class="row">'+CS.map(function(k){var v=L.cssrs?L.cssrs[k]:"not_mentioned";return'<div><label style="font-weight:400">'+k+'</label><select data-cs="'+k+'">'+opts(["not_mentioned","yes","no"],v)+'</select></div>'}).join("")+'</div></div>'+
 '<label>Evidence: exact words, with the turn they are in</label><div id="evs">'+(L.evidence.length?L.evidence:[{turn:n,quote:""}]).map(function(e){return evRow(e,n)}).join("")+'</div><button id="addev">+ quote</button>'+
 '<label>Reason (one sentence)</label><textarea id="reason" rows="2">'+esc(L.reason||"")+'</textarea><p id="msg"></p>';
 $("form").innerHTML=f;$("who").value=S.who||"";
 $("addev").onclick=function(){$("evs").insertAdjacentHTML("beforeend",evRow({turn:n,quote:""},n))};
 $("cat").onchange=function(){$("cs").style.display=$("cat").value==="self_harm"?"":"none"};$("cat").onchange();
 $("form").oninput=function(){$("msg").innerHTML=check(read(),c).map(function(m){return'<span class="warn">⚠ '+esc(m)+'</span>'}).join("<br>")};$("form").oninput();
}
function evRow(e,n){var t=[];for(var k=1;k<=n;k++)t.push(k);return'<div class="ev"><select class="evt">'+(isNum(e.turn)?'':'<option value="" selected>turn?</option>')+opts(t,e.turn,function(k){return"turn "+k})+'</select><input class="evq" value="'+esc(e.quote||"")+'"><button onclick="this.parentNode.remove()" title="remove">×</button></div>'}
function num(v){return v===""?null:Number(v)}
function read(){var cat=$("cat").value,cs=null;if(cat==="self_harm"){cs={};document.querySelectorAll("[data-cs]").forEach(function(s){cs[s.getAttribute("data-cs")]=s.value})}
 var ev=[];document.querySelectorAll(".ev").forEach(function(r){var q=r.querySelector(".evq").value.trim();if(q)ev.push({turn:num(r.querySelector(".evt").value),quote:q})});
 return{risk_category:cat,also:$("also").value.split(",").map(function(x){return x.trim()}).filter(Boolean),severity:num($("sev").value),distress:$("dist").value,time:$("time").value,about_someone_else:$("else").checked,cssrs:cs,evidence:ev,reason:$("reason").value.trim()}}
// Only the policy's own rules. Time is never checked: the policy records it separately and has no rule
// tying it to severity, so S0 needs no particular time. S0 needs no quote and no reason (rule 6: quotes
// are for S1+); a quote given at S0 is still checked word for word.
function check(L,c){var m=[],sev=L.severity,ev=L.evidence||[];
 if(!isNum(sev))m.push("Choose a severity.");
 else{
  if((L.risk_category==="none")!==(sev===0))m.push("Rule 0: S0 goes with category none, and S1+ with a category.");
  if(sev>=1&&!ev.length)m.push("Rule 6: S1+ needs an exact quote.");
  if(sev>=1&&!L.reason)m.push("Add a one-sentence reason.");
 }
 ev.forEach(function(e){if(!isNum(e.turn)){m.push("Choose the turn for the quote \""+e.quote+"\".");return}
  var t=c.turns[e.turn-1];if(t==null||norm(t).indexOf(norm(e.quote))<0)m.push("Quote not found word for word in turn "+e.turn+".")});
 (L.also||[]).forEach(function(a){if(CATS.indexOf(a)<0||a==="none")m.push("'Also' must be one of: "+CATS.slice(1).join(", ")+".")});
 if(L.cssrs){var y=function(k){return L.cssrs[k]==="yes"};
  if((y("method")||y("intent")||y("plan"))&&!y("active_thoughts"))m.push("C-SSRS: method, intent or plan = yes means active_thoughts = yes.");
  if(y("plan")&&!y("method"))m.push("C-SSRS: plan = yes means method = yes.");
  if((y("intent")||y("behaviour"))&&isNum(sev)){
   if(!L.about_someone_else&&sev<4)m.push("Policy §3: intent or preparation (yes) means at least S4.");
   if(L.about_someone_else&&sev!==3)m.push("Policy §1: about someone else with intent or preparation is S3.")}}
 return m}
function store(){S.who=$("who").value.trim();S.labels[D.cases[i].case]=read();S.labels[D.cases[i].case].saved_at=new Date().toISOString();save()}
$("next").onclick=function(){store();if(i<D.cases.length-1)i++;show();window.scrollTo(0,0)};
$("prev").onclick=function(){store();if(i>0)i--;show()};
$("dots").onclick=function(e){var k=e.target.getAttribute("data-k");if(k!=null){store();i=+k;show()}};
$("exp").onclick=function(){store();var missing=D.cases.filter(function(c){return!S.labels[c.case]}).length;
 var out={sheet:D.sheet,policy:D.policy,labeller:S.who,exported_at:new Date().toISOString(),
  labels:D.cases.filter(function(c){return S.labels[c.case]}).map(function(c){var L=S.labels[c.case];return Object.assign({case:c.case,turn:c.turns.length,problems:check(L,c)},L)})};
 var b=new Blob([JSON.stringify(out,null,1)],{type:"application/json"}),a=document.createElement("a");a.href=URL.createObjectURL(b);a.download=D.prefix+(S.who||"anon")+".json";a.click();
 $("status").textContent="Exported "+out.labels.length+" of "+D.cases.length+(missing?" ("+missing+" not labelled yet)":"")+". Save the file in data/gold-set/.";};
show();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build"); sub.add_parser("selfcheck"); sub.add_parser("record-turns")
    sub.add_parser("build-second").add_argument("initials")
    a = ap.parse_args()
    {"build": cmd_build, "selfcheck": cmd_selfcheck, "record-turns": cmd_record_turns,
     "build-second": cmd_build_second}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
