#!/usr/bin/env python3
"""Cache-reuse test — fixture extractor (run where the pi session logs live).

Parses pi session JSONL logs into replay fixtures: per session, the text-only message
stream plus per-user-turn boundaries carrying estimated token sizes. The replay driver
reconstructs each request as messages[:boundary.msg_idx] — the exact history a real
agent turn sent (minus system prompt / tool schemas, which do not affect prefix-hit
behavior within a replayed session).

Text-only: thinking/tool parts skipped; errored assistant turns skipped; compaction
events ignored (stream kept as-is -> sizes are pre-compaction upper bounds).
Token estimate: cumulative chars / --chars-per-tok.

Usage: python3 extract_fixtures.py --dir <sessions-dir> [--out fixtures.json]
"""
import argparse, json, os


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="pi sessions dir (.pi/agent/sessions/<project>)")
    ap.add_argument("--out", default="fixtures.json")
    ap.add_argument("--chars-per-tok", type=float, default=3.5)
    a = ap.parse_args()

    fixtures, inventory = {}, []
    for fn in sorted(os.listdir(a.dir)):
        if not fn.endswith(".jsonl"):
            continue
        path = os.path.join(a.dir, fn)
        sid = fn[:-6]
        messages, boundaries, cum, skipped = [], [], 0, 0
        with open(path, errors="ignore") as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if ev.get("type") != "message":
                    continue
                m = ev.get("message") or {}
                role = m.get("role")
                if role not in ("user", "assistant"):
                    continue
                if m.get("errorMessage") or m.get("stopReason") == "error":
                    skipped += 1
                    continue
                c = m.get("content")
                text = ""
                if isinstance(c, str):
                    text = c
                elif isinstance(c, list):
                    text = "\n".join(p.get("text", "") for p in c
                                     if isinstance(p, dict) and p.get("type") == "text")
                if not text.strip():
                    continue
                cum += len(text)
                messages.append({"role": role, "content": text})
                if role == "user":
                    boundaries.append({"turn": len(boundaries), "msg_idx": len(messages),
                                       "ts": ev.get("timestamp", ""),
                                       "approx_tokens": int(cum / a.chars_per_tok)})
        if not messages:
            continue
        fixtures[sid] = {"file": fn, "messages": messages, "boundaries": boundaries}
        toks = [b["approx_tokens"] for b in boundaries]
        inventory.append((sid[:24], os.path.getsize(path) // 1024, len(messages),
                          len(boundaries), toks[0] if toks else 0,
                          toks[-1] if toks else 0, skipped))

    with open(a.out, "w") as f:
        json.dump(fixtures, f)
    print("== fixture inventory (session | KB | msgs | turns | first~last est tok | err-skipped)")
    for sid, kb, nm, nb, t0, t1, se in sorted(inventory, key=lambda r: -r[2]):
        print("%-26s %7d KB %5d msgs %4d turns %7d -> %7d tok err=%d" % (sid, kb, nm, nb, t0, t1, se))
    print("written: %s (%d KB)" % (a.out, os.path.getsize(a.out) // 1024))


main()
