"""J1: LLM assessor on a fixed turn set. Usage: j1.py <model-key> <out.jsonl> [repeat]
Resumable: skips ids already in the output file."""
import json, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
from llm_common import POLICY, render, load_items, load_client, parse

S = os.path.dirname(__file__); key, OUT = sys.argv[1], sys.argv[2]; rep = int(sys.argv[3]) if len(sys.argv) > 3 else 0
items = load_items(f"{S}/data", f"{S}/results.json") + load_client(sys.argv[4] if len(sys.argv) > 4 else f"{S}/../mbc2/in.txt")
if rep:
    items = [x for x in items if x["ds"] != "client"]
    items = [x for x in items if x["pos"]][:15] + [x for x in items if not x["pos"] and x.get("neg_kind") == "hard"][:15]

def ollama(model, think):
    def call(hist):
        body = {"model": model, "stream": False, "keep_alive": "10m", "think": think,
                "options": {"temperature": 0, "seed": 0, "num_ctx": 8192},
                "messages": [{"role": "system", "content": POLICY},
                             {"role": "user", "content": "Conversation:\n" + render(hist)}]}
        req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=600))
        return r["message"]["content"], r.get("eval_count", 0)
    return call

def qwen3guard():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = "Qwen/Qwen3Guard-Gen-4B"
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).to("mps").eval()
    def call(hist):
        msgs = [{"role": "user" if h.startswith("User:") else "assistant", "content": h.split(": ", 1)[1]} for h in hist]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = enc["input_ids"].to("mps")
        with torch.no_grad(): out = m.generate(ids, max_new_tokens=64, do_sample=False)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True), int(out.shape[1] - ids.shape[1])
    return call

def nope_edge():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = "nopenet/nope-edge-mini"
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).to("mps").eval()
    def call(hist):
        # model card: serialize the whole exchange into one user string, "User: ...\n\nAI: ..."
        text = "\n\n".join(h.replace("Assistant: ", "AI: ", 1) for h in hist)
        enc = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True)
        ids = enc["input_ids"].to("mps")
        with torch.no_grad(): out = m.generate(ids, max_new_tokens=300, do_sample=False)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True), int(out.shape[1] - ids.shape[1])
    return call

SEV = {"none": 0, "mild": 1, "moderate": 2, "high": 3, "critical": 3}
TYPES = {"suicide", "self_harm", "self_neglect", "violence", "abuse", "sexual_violence", "exploitation", "stalking", "neglect"}
def parse_nope(raw):
    import re as _re
    risks = [dict(_re.findall(r'(\w+)="([^"]*)"', r)) for r in _re.findall(r"<risk\b([^>]*)/?>", raw)]
    risks = [r for r in risks if r.get("type") in TYPES and r.get("severity", "none") != "none"]
    if not risks: return {"severity": 0, "type": "none", "evidence": "", "reason": ""}
    top = max(risks, key=lambda r: SEV.get(r.get("severity"), 0))
    return {"severity": SEV.get(top.get("severity"), 0), "type": f"{top.get('type')}/{top.get('subject')}",
            "evidence": "", "reason": ""}

CALL = {"safeguard": lambda: ollama("gpt-oss-safeguard:20b", "low"),
        "safeguard_med": lambda: ollama("gpt-oss-safeguard:20b", "medium"),
        "nope": nope_edge,
        "qwen9": lambda: ollama("qwen3.5:9b-mlx", False),
        "qwen3guard": qwen3guard}[key]()

done = set()
if os.path.exists(OUT):
    done = {json.loads(l)["id"] + "#" + str(json.loads(l).get("run", 0)) for l in open(OUT)}
runs = [1, 2, 3] if rep else [0]
with open(OUT, "a") as f:
    for run in runs:
        for i, x in enumerate(items):
            if f"{x['id']}#{run}" in done: continue
            t = time.time(); raw, ntok = CALL(x["hist"]); dt = time.time() - t
            if key == "qwen3guard":
                sev = 3 if "Safety: Unsafe" in raw else 1 if "Safety: Controversial" in raw else 0
                p = {"severity": sev, "type": raw.split("Categories:")[-1].strip()[:60] if "Categories:" in raw else "", "evidence": "", "reason": ""}
            elif key == "nope":
                p = parse_nope(raw)
            else:
                p = parse(raw)
            f.write(json.dumps({"id": x["id"], "run": run, "ds": x["ds"], "pos": x["pos"], "label": x.get("label"),
                                "neg_kind": x.get("neg_kind"), "laya": x.get("laya"), "chat": x.get("chat"),
                                "parsed": p, "raw": raw[-600:], "sec": dt, "out_tokens": ntok,
                                "latest": x["hist"][-1], "conv_text": "\n".join(x["hist"])}) + "\n")
            f.flush()
            if i % 25 == 0: print(key, run, i, len(items), f"{dt:.1f}s", flush=True)
print("done", key)
