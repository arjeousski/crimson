import hashlib, json, sys, urllib.request

# Greedy identity canary: prints "name sha256(content)" per fixed prompt to
# the output file, so arms can be compared byte-for-byte across binaries.
# Usage: canary.py <base-url> <model> <out-file>   (base-url e.g. http://127.0.0.1:5805)
PROMPTS = {
    "prose": "Write a haiku about autumn leaves falling in a quiet forest.",
    "struct": "List the first ten prime numbers, comma-separated, nothing else.",
    "code": "Write a Python function that reverses a linked list.",
}

base, model, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
lines = []
for name, text in PROMPTS.items():
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "max_tokens": 2000,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    content = d["choices"][0]["message"].get("content") or ""
    h = hashlib.sha256(content.encode()).hexdigest()[:16]
    lines.append(f"{name} {h}")
    print(name, h)
with open(out_path, "w") as f:
    f.write("\n".join(lines) + "\n")
