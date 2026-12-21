#!/usr/bin/env python3
"""Cache-reuse test — replay driver.

Replays REAL captured agent traffic (fixtures from extract_fixtures.py) as cache-reuse
load against a running server, in the NATIVE chain pattern: each turn's prompt is the
previous prompt + the reply this run actually generated + the next captured user
message. Real agents re-send their own outputs, so the fed sequence stays a strict
prefix of the next prompt and the engine live-resumes it (resume.rs: sess.fed <= same)
with no checkpoint needed. Re-sending captured history WITHOUT the generated replies
breaks that chain at the previous prompt end and forces full re-prefills — measured
2026-12-15 (fast-mode run: sessions whose checkpoints did not survive re-prefilled
every turn, reused=0 despite prefix matching).

Each slot = a contiguous turn range of one captured conversation. Inter-turn pacing is
compressed agent-like rhythm (default 3-10 s). A RAM guard aborts a slot when
MemAvailable drops below --guard-gib (the v2 OOM lesson: host-cache planes come 1:1
out of available RAM; available ~= 18.5 GiB - host_total_bytes on the 62 GiB box).

Workflow tiers (built-in specs, session-prefix + token range per slot):
  fast1/fast2  two slots x short ranges (<=12k / <=25k tok) — the standard loop that
               fits the 5-min total budget (~60-90 s per workflow; run_window.sh default)
  w1  all four slots end <64k        (handed fast path)
  w2  two small + two crossing 64k   (mixed)
  w3  two large (>90k) + two small   (large-dominant pressure)

--seq runs a workflow's slots one after another instead of concurrently. Concurrent
interleaving of multiple sessions thrashes the shelf (LRU evicts a session's planes ->
full re-prefill every turn; measured 2026-12-15), so sequential is the agent-like
handoff pattern the fast tier measures by default.

Usage: python3 replay_test.py --fixtures F.json --out-dir DIR --workflows fast1,fast2
       [--url URL] [--model M] [--pacing-min S] [--pacing-max S] [--guard-gib G]
       [--max-turns N] [--cap-tok T] [--gen-tokens N] [--slots 0,1,2,3] [--seq]
"""
import argparse, json, os, random, sys, threading, time, urllib.error, urllib.request

SPECS = {
    "contend": [("2026-12-09T23-43", 40000, 58000), ("2026-12-09T21-51", 25000, 40553),
                ("2026-12-12T15-45", 50000, 70000), ("2026-12-10T12-42", 50000, 70000)],
    "fast1": [("2026-12-09T23-43", 0, 12000), ("2026-12-10T12-42", 0, 12000)],
    "fast2": [("2026-12-12T15-45", 0, 12000), ("2026-12-09T21-51", 0, 25000)],
    "w1": [("2026-12-09T23-43", 0, 58000), ("2026-12-09T21-51", 0, 40000),
           ("2026-12-12T15-45", 0, 50000), ("2026-12-10T12-42", 0, 50000)],
    "w2": [("2026-12-09T21-51", 0, 40000), ("2026-12-09T23-43", 0, 58000),
           ("2026-12-12T15-45", 55000, 90000), ("2026-12-10T12-42", 55000, 90000)],
    "w3": [("2026-12-12T15-45", 90000, 150000), ("2026-12-10T12-42", 90000, 158000),
           ("2026-12-09T23-43", 0, 58000), ("2026-12-09T21-51", 0, 40000)],
}

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--fixtures", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--workflows", default="fast1,fast2")
ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
ap.add_argument("--model", default="amd-engine")
ap.add_argument("--pacing-min", type=float, default=3.0)
ap.add_argument("--pacing-max", type=float, default=10.0)
ap.add_argument("--guard-gib", type=int, default=3)
ap.add_argument("--max-turns", type=int, default=35)
ap.add_argument("--cap-tok", type=int, default=150000)
ap.add_argument("--gen-tokens", type=int, default=48)
ap.add_argument("--slots", default="0,1")
ap.add_argument("--seq", action="store_true",
                help="run slots sequentially (agent-like handoff; avoids shelf thrash)")
A = ap.parse_args()

fx = json.load(open(A.fixtures))
SLOTS = [int(s) for s in A.slots.split(",")]
RAM_MIN_KB = A.guard_gib * 1024 * 1024
lock = threading.Lock()


def find(prefix):
    m = [k for k in fx if k.startswith(prefix)]
    assert len(m) == 1, (prefix, m)
    return m[0]


def select_range(sid, lo, hi):
    bs = fx[sid]["boundaries"]
    start = next((b for b in bs if b["approx_tokens"] >= lo), bs[0])
    cands = [b for b in bs if b["approx_tokens"] <= min(hi, A.cap_tok)]
    end = cands[-1] if cands else bs[-1]
    if end["turn"] - start["turn"] + 1 > A.max_turns:
        end = bs[min(start["turn"] + A.max_turns - 1, len(bs) - 1)]
    return start, end


def ram_ok():
    try:
        for l in open("/proc/meminfo"):
            if l.startswith("MemAvailable"):
                return int(l.split()[1]) >= RAM_MIN_KB
    except Exception:
        pass
    return True


def record(wf, rec):
    with lock:
        with open(os.path.join(A.out_dir, "results-%s.jsonl" % wf), "a") as f:
            f.write(json.dumps(rec) + "\n")


def post(payload):
    req = urllib.request.Request(A.url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read()), t0, time.time(), r.status
    except urllib.error.HTTPError as e:
        return None, t0, time.time(), e.code
    except Exception as e:
        return None, t0, time.time(), str(e)[:80]


def gen_text(resp):
    try:
        return ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    except Exception:
        return ""


def run_slot(wf, slot, spec):
    prefix, lo, hi = spec
    sid = find(prefix)
    start, end = select_range(sid, lo, hi)
    bounds = fx[sid]["boundaries"][start["turn"]:end["turn"] + 1]
    msgs_all = fx[sid]["messages"]
    # Native-style chained history: ends at the first turn's user message; grows by
    # [generated reply] + [next captured user message] after every turn. Captured
    # assistant replies between boundaries are replaced by this run's own generations.
    hist = list(msgs_all[:bounds[0]["msg_idx"]])
    record(wf, {"wf": wf, "slot": slot, "phase": "plan", "sid": sid,
                "range": [start["turn"], end["turn"]], "n_bounds": len(bounds),
                "est": [start["approx_tokens"], end["approx_tokens"]]})
    for i, b in enumerate(bounds):
        if not ram_ok():
            record(wf, {"wf": wf, "slot": slot, "phase": "abort", "reason": "ram_guard", "at_turn": i})
            return
        payload = {"model": A.model, "messages": list(hist),
                   "max_tokens": A.gen_tokens, "chat_template_kwargs": {"enable_thinking": False}}
        resp, t0, t1, st = post(payload)
        u = (resp or {}).get("usage") or {}
        record(wf, {"wf": wf, "slot": slot, "phase": "turn%d" % i, "t0": t0, "t1": t1,
                    "wall": round(t1 - t0, 2), "status": st, "est_tok": b["approx_tokens"],
                    "prompt_tokens": u.get("prompt_tokens") or u.get("prompt_eval_count")})
        if resp is None:
            time.sleep(5)
            resp, t0, t1, st = post(payload)
            record(wf, {"wf": wf, "slot": slot, "phase": "turn%d-retry" % i, "t0": t0, "t1": t1,
                        "wall": round(t1 - t0, 2), "status": st})
            if resp is None:
                return
        hist.append({"role": "assistant", "content": gen_text(resp).strip() or "."})
        if i + 1 < len(bounds):
            nb = bounds[i + 1]
            for m in msgs_all[b["msg_idx"]:nb["msg_idx"] - 1]:
                if m["role"] != "assistant":
                    hist.append(m)
            hist.append(msgs_all[nb["msg_idx"] - 1])
        time.sleep(random.uniform(A.pacing_min, A.pacing_max))


def main():
    for wf in A.workflows.split(","):
        specs = SPECS[wf]
        active = [s for s in SLOTS if s < len(specs)]
        t_start = time.time()
        if A.seq:
            for s in active:
                run_slot(wf, s, specs[s])
        else:
            threads = [threading.Thread(target=run_slot, args=(wf, s, specs[s])) for s in active]
            for i, t in enumerate(threads):
                t.start()
                time.sleep(2)
            for t in threads:
                t.join()
        print("workflow %s done in %.1fs" % (wf, time.time() - t_start), flush=True)


main()
