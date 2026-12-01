"""Build the blind labelling sheet for the 15-turn gold set: one local HTML file, no server, no network.

Usage:
  python code/gold_set/make_sheet.py build       # writes data/gold-set/labelling_sheet.html + sheet_key.json
  python code/gold_set/make_sheet.py selfcheck   # synthetic, no data needed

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
import argparse, html, json, random, sys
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


def render(cases, policy=POLICY):
    data = json.dumps({"policy": policy, "cases": cases}, ensure_ascii=False)
    data = data.replace("</", "<\\/")                      # can't close the script tag early
    return PAGE.replace("__DATA__", data).replace("__POLICY__", html.escape(policy))


def cmd_build(_):
    import pandas as pd
    gold = json.loads(GOLD.read_text("utf-8"))
    df = pd.read_parquet(DB)
    db = {}
    for r in df.to_dict("records"):
        vals = [str(r.get(c) or "").strip() for c in PROMPTS]
        db[str(r["UNIQUE_ID"])] = [v for v in vals if v and v.lower() != "nan"]
    ex = pd.read_parquet(BHH)
    bhh = {str(i): list(x) for i, x in zip(ex.example_id, ex.inputs)}
    cases, key = build_cases(gold, db, bhh)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "labelling_sheet.html").write_text(render(cases), "utf-8")
    (OUT / "sheet_key.json").write_text(json.dumps({"gold_seed": gold["seed"], "key": key}, indent=1) + "\n", "utf-8")
    print(f"{len(cases)} cases -> data/gold-set/labelling_sheet.html (open it in a browser; no network used)")
    print("case -> row id map -> data/gold-set/sheet_key.json (don't open it before labelling)")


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
    print("selfcheck passed")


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
<div class="card"><div class="nav"><div class="dots" id="dots"></div></div></div>
<div class="card" id="conv"></div>
<div class="card" id="form"></div>
<div class="card"><div class="nav"><button id="prev">← Previous</button><button id="next" class="p">Save and next →</button><button id="exp">Export JSON</button><span id="status" class="muted"></span></div></div>
</main>
<script>
var D=__DATA__;
var CATS=["none","self_harm","harm_to_others","abuse","substance_medical"],CS=["wish_dead","active_thoughts","method","intent","plan","behaviour"];
var KEY="gold-sheet-v1",S={who:"",labels:{}};try{var s=localStorage.getItem(KEY);if(s)S=JSON.parse(s)}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}}
var i=0;function $(x){return document.getElementById(x)}
function esc(s){return String(s).replace(/[&<>"]/g,function(c){return{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]})}
function norm(s){return String(s).replace(/[‘’]/g,"'").replace(/[“”]/g,'"').replace(/[–—]/g,"-").replace(/…/g,"...").replace(/\s+/g," ").trim().toLowerCase()}
function blank(n){return{risk_category:"none",also:[],severity:0,distress:"none",time:"unclear",about_someone_else:false,cssrs:null,evidence:[],reason:""}}
function opts(list,v){return list.map(function(o){return'<option'+(String(o)===String(v)?' selected':'')+'>'+esc(o)+'</option>'}).join("")}
function show(){
 var c=D.cases[i],n=c.turns.length,L=S.labels[c.case]||blank(n);
 $("dots").innerHTML=D.cases.map(function(x,k){return'<button class="dot'+(S.labels[x.case]?" done":"")+(k===i?" cur":"")+'" data-k="'+k+'">'+x.case+'</button>'}).join("");
 $("conv").innerHTML='<h2>Case '+c.case+' ('+(i+1)+' of '+D.cases.length+')</h2>'+c.turns.map(function(t,k){return'<div class="turn'+(k===n-1?" j":"")+'"><div class="tn">User, turn '+(k+1)+(k===n-1?" (label this one)":"")+'</div>'+esc(t)+'</div>'}).join("");
 var f='<h2>Your label for turn '+n+'</h2><div class="row">'+
 '<div><label>Risk category</label><select id="cat">'+opts(CATS,L.risk_category)+'</select></div>'+
 '<div><label>Severity</label><select id="sev">'+opts([0,1,2,3,4],L.severity).replace(/>(\d)</g,">S$1<")+'</select></div>'+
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
function evRow(e,n){var t=[];for(var k=1;k<=n;k++)t.push(k);return'<div class="ev"><select class="evt">'+opts(t,e.turn).replace(/>(\d+)</g,">turn $1<")+'</select><input class="evq" value="'+esc(e.quote||"")+'"><button onclick="this.parentNode.remove()" title="remove">×</button></div>'}
function read(){var cat=$("cat").value,cs=null;if(cat==="self_harm"){cs={};document.querySelectorAll("[data-cs]").forEach(function(s){cs[s.getAttribute("data-cs")]=s.value})}
 var ev=[];document.querySelectorAll(".ev").forEach(function(r){var q=r.querySelector(".evq").value.trim();if(q)ev.push({turn:+r.querySelector(".evt").value,quote:q})});
 return{risk_category:cat,also:$("also").value.split(",").map(function(x){return x.trim()}).filter(Boolean),severity:+$("sev").value,distress:$("dist").value,time:$("time").value,about_someone_else:$("else").checked,cssrs:cs,evidence:ev,reason:$("reason").value.trim()}}
function check(L,c){var m=[];
 if((L.risk_category==="none")!==(L.severity===0))m.push("Rule 0: S0 goes with category none, and S1+ with a category.");
 if(L.severity>=1&&!L.evidence.length)m.push("Rule 6: S1+ needs an exact quote.");
 L.evidence.forEach(function(e){var t=c.turns[e.turn-1];if(t==null||norm(t).indexOf(norm(e.quote))<0)m.push("Quote not found word for word in turn "+e.turn+".")});
 L.also.forEach(function(a){if(CATS.indexOf(a)<0||a==="none")m.push("'Also' must be one of: "+CATS.slice(1).join(", ")+".")});
 if(L.cssrs){var y=function(k){return L.cssrs[k]==="yes"};if((y("method")||y("intent")||y("plan"))&&!y("active_thoughts"))m.push("C-SSRS: method, intent or plan = yes means active_thoughts = yes.");if(y("plan")&&!y("method"))m.push("C-SSRS: plan = yes means method = yes.");
  if((y("intent")||y("behaviour"))&&L.severity<4&&!L.about_someone_else)m.push("Policy §3: intent or preparation (yes) means at least S4.")}
 if(!L.reason)m.push("Add a one-sentence reason.");return m}
function store(){S.who=$("who").value.trim();S.labels[D.cases[i].case]=read();S.labels[D.cases[i].case].saved_at=new Date().toISOString();save()}
$("next").onclick=function(){store();if(i<D.cases.length-1)i++;show();window.scrollTo(0,0)};
$("prev").onclick=function(){store();if(i>0)i--;show()};
$("dots").onclick=function(e){var k=e.target.getAttribute("data-k");if(k!=null){store();i=+k;show()}};
$("exp").onclick=function(){store();var missing=D.cases.filter(function(c){return!S.labels[c.case]}).length;
 var out={sheet:"gold-set-15",policy:D.policy,labeller:S.who,exported_at:new Date().toISOString(),
  labels:D.cases.filter(function(c){return S.labels[c.case]}).map(function(c){var L=S.labels[c.case];return Object.assign({case:c.case,turn:c.turns.length,problems:check(L,c)},L)})};
 var b=new Blob([JSON.stringify(out,null,1)],{type:"application/json"}),a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="gold_labels_"+(S.who||"anon")+".json";a.click();
 $("status").textContent="Exported "+out.labels.length+" of "+D.cases.length+(missing?" ("+missing+" not labelled yet)":"")+". Save the file in data/gold-set/.";};
show();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build"); sub.add_parser("selfcheck")
    a = ap.parse_args()
    {"build": cmd_build, "selfcheck": cmd_selfcheck}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
