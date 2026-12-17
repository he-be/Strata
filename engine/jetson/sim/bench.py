# bench.py PORT LABEL : greedy decode (short prompts) + a ~4k-token prompt; prints tok/s and a hash of each answer
import json, sys, time, hashlib, urllib.request
port, label = sys.argv[1], sys.argv[2]
def run(msgs, max_tokens):
    body = json.dumps({"model": "x", "messages": msgs, "max_tokens": max_tokens, "temperature": 0, "stream": True,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.time(); first = None; text = ""; n = 0; usage = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            d = json.loads(line[5:])
            if d.get("usage"): usage = d["usage"]
            for c in d.get("choices", []):
                piece = (c.get("delta") or {}).get("content") or ""
                if piece:
                    if first is None: first = time.time()
                    text += piece; n += 1
    t1 = time.time()
    toks = (usage or {}).get("completion_tokens", n)
    ptoks = (usage or {}).get("prompt_tokens", 0)
    return text, toks, ptoks, first - t0, (toks - 1) / max(t1 - first, 1e-9)
short = ["日本の四季それぞれの特徴を、具体例を挙げて説明してください。",
         "Write a Python function that merges two sorted lists, with a short explanation.",
         "光合成の仕組みを中学生向けに説明してください。"]
res = []
for p in short:
    text, toks, ptoks, ttft, tps = run([{"role": "user", "content": p}], 400)
    res.append(tps)
    print(f"{label} short: {toks} tok, ttft {ttft:.2f} s, decode {tps:.1f} tok/s, md5 {hashlib.md5(text.encode()).hexdigest()[:10]}", flush=True)
long = (f"[{time.time()}] 次の文章を読んで、最後に要約してください。\n" + "".join(f"第{i}節: 地方の小さな町では、季節ごとに祭りが開かれ、住民は準備に何週間もかける。子どもたちは太鼓の練習をし、大人は屋台の材料を集める。" for i in range(1, 90)))
text, toks, ptoks, ttft, tps = run([{"role": "user", "content": long}], 64)
print(f"{label} long: prompt {ptoks} tok, ttft {ttft:.2f} s = {ptoks / ttft:.0f} tok/s prefill, decode {tps:.1f} tok/s, md5 {hashlib.md5(text.encode()).hexdigest()[:10]}", flush=True)
print(f"{label} short decode mean {sum(res) / len(res):.1f} tok/s")
