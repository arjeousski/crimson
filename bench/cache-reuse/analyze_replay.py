#!/usr/bin/env python3
"""Cache-reuse test — analyzer + native-baseline verdict.

Joins replay records with the engine round-log (first lines carry prompt_ms/reused/
prefix), computes per-workflow turn-reuse rate and prompt_ms medians by size bucket,
and grades against the NATIVE baseline measured from real pi-session traffic on this
deployment (2026-12-14/15 round-log, healthy-RAM medians):

    bucket     native prompt_ms med   native reuse
    <10k       ~366 ms                59%
    10-32k     ~1741 ms               96%
    32-64k     ~1843 ms               87%
    64-128k    ~628 ms                85%
    >128k      ~392 ms                91%

Acceptance ("similar speed as native pi session"): per workflow, reuse >= 80% AND
reused-turn prompt_ms median <= 2000 ms. Overall ITERATION PASS when every executed
workflow passes.

Usage: python3 analyze_replay.py --window-dir DIR [--round-log PATH]
"""
import argparse, json, os, re, statistics as st, sys

REUSE_MIN = 0.80
PMS_MED_MAX = 2000
BUCKETS = [(0, 10000, "<10k"), (10000, 32000, "10-32k"), (32000, 65536, "32-64k"),
           (65536, 131072, "64-128k"), (131072, 10 ** 9, ">128k")]

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--window-dir", required=True)
ap.add_argument("--round-log", default=os.path.expanduser("~/llama-swap/round-log.jsonl"))
A = ap.parse_args()

recs = []
for fn in sorted(os.listdir(A.window_dir)):
    m = re.match(r"results-(.+)\.jsonl$", fn)
    if not m:
        continue
    for line in open(os.path.join(A.window_dir, fn), errors="ignore"):
        try:
            recs.append(json.loads(line))
        except Exception:
            pass

ts = [r["t0"] for r in recs if r.get("t0")] + [r["t1"] for r in recs if r.get("t1")]
rl_first = []
if ts:
    t_lo, t_hi = min(ts) - 120, max(ts) + 120
    for line in open(A.round_log, errors="ignore"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if t_lo <= r.get("t", 0) <= t_hi and "prompt_ms" in r:
            rl_first.append(r)


def match_rl(rec):
    pn, t0 = rec.get("prompt_tokens"), rec.get("t0")
    if not t0:
        return None
    cands = [r for r in rl_first if abs(r.get("t", 0) - t0) <= 300]
    if pn is not None:
        near = [r for r in cands if abs(r.get("prompt_n", 0) - pn) <= max(16, pn * 0.02)]
        if near:
            return min(near, key=lambda r: abs(r.get("t", 0) - t0))
    return min(cands, key=lambda r: abs(r.get("t", 0) - t0)) if cands else None


parked, evicts, panics = [], 0, 0
sp = os.path.join(A.window_dir, "stderr.log")
if os.path.exists(sp):
    for line in open(sp, errors="ignore"):
        m = re.search(r"shelf: parked (\d+) tok \((\d+) B, handed=(\w+)\)", line)
        if m:
            parked.append((int(m.group(1)), m.group(3) == "true"))
        elif re.search(r"shelf: evict ", line):
            evicts += 1
        if re.search(r"panicked at", line):
            panics += 1

print("== cache-reuse replay verdict ==")
print("records: %d | round-log first-lines: %d | shelf parks: %d | evicts: %d | panic lines: %d (capture may replay history — wrapper pid check authoritative)"
      % (len(recs), len(rl_first), len(parked), evicts, panics))

unmatched, all_pass, executed = 0, True, 0
WFS = sorted(set(r["wf"] for r in recs if r.get("wf")))
for wf in WFS:
    rs = [r for r in recs if r["wf"] == wf]
    plans = [r for r in rs if r["phase"] == "plan"]
    turns = [r for r in rs if r["phase"].startswith("turn") and not r["phase"].endswith("retry")]
    aborts = [r for r in rs if r["phase"] == "abort"]
    errs = [r for r in rs if (isinstance(r.get("status"), int) and r["status"] >= 400) or isinstance(r.get("status"), str)]
    if not turns:
        continue
    executed += 1
    reused = joined = 0
    pms_re, bucket_pms = [], {}
    for r in turns:
        m = match_rl(r)
        if m is None:
            unmatched += 1
            continue
        joined += 1
        if m.get("reused"):
            reused += 1
        pm = m.get("prompt_ms")
        if pm is not None and m.get("reused"):
            pms_re.append(pm)
            for lo, hi, nm in BUCKETS:
                if lo <= (r.get("est_tok") or 0) < hi:
                    bucket_pms.setdefault(nm, []).append(pm)
    walls = [r["wall"] for r in turns if "wall" in r]
    reuse_pct = 100.0 * reused / joined if joined else 0.0
    pms_med = st.median(pms_re) if pms_re else -1
    ok = joined > 0 and reuse_pct >= REUSE_MIN * 100 and 0 <= pms_med <= PMS_MED_MAX
    all_pass = all_pass and ok
    print("\n-- %s: slots=%d turns=%d (joined %d) errors=%d aborts=%d -> %s"
          % (wf, len(plans), len(turns), joined, len(errs), len(aborts), "PASS" if ok else "FAIL"))
    for p in plans:
        print("   plan: sid=%s turns %s est %s tok" % (p["sid"][:20], p["range"], p["est"]))
    print("   reuse %.0f%% (target >=80%%) | reused prompt_ms med %.0f (target <=%d) | wall med %.1fs max %.1fs"
          % (reuse_pct, pms_med, PMS_MED_MAX, st.median(walls) if walls else -1, max(walls) if walls else -1))
    for nm in ("32-64k", "64-128k", ">128k"):
        if nm in bucket_pms:
            print("   bucket %-8s n=%d prompt_ms med=%.0f" % (nm, len(bucket_pms[nm]), st.median(bucket_pms[nm])))
    for e in errs[:3]:
        print("   ERR slot=%s phase=%s status=%s" % (e.get("slot"), e.get("phase"), e.get("status")))
    for a in aborts:
        print("   ABORT slot=%s reason=%s at_turn=%s" % (a.get("slot"), a.get("reason"), a.get("at_turn")))

long_copy = [p for p in parked if p[0] > 65536 and not p[1]]
print("\n-- shelf: parks=%d handed=%d long-copy-fallback(>64k)=%d evicts=%d" % (len(parked), sum(1 for p in parked if p[1]), len(long_copy), evicts))
print("unmatched turn requests: %d" % unmatched)
tot_err = sum(1 for r in recs if (isinstance(r.get("status"), int) and r["status"] >= 400) or isinstance(r.get("status"), str))
print("request errors: %d" % tot_err)
print("\nITERATION %s%s" % ("PASS" if all_pass and executed else "FAIL", "" if executed else " (no workflows executed)"))
