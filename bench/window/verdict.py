#!/usr/bin/env python3
"""Standard verdict.txt generator for window dirs.

Usage: verdict.py <windowdir> <control-arm>

Reads <arm>/metrics.json (flat numeric/string dict each driver writes) and
<arm>/canary.txt (from canary.py), prints a fixed-format table: metrics per
arm with delta% vs control, identity PASS/FAIL per arm vs control canary,
gate status from <arm>/gate.txt. Output goes to stdout; redirect to
<windowdir>/verdict.txt.
"""
import json, os, sys

win, control = sys.argv[1], sys.argv[2]
arms = sorted(
    d for d in os.listdir(win)
    if os.path.isdir(os.path.join(win, d)) and os.path.exists(os.path.join(win, d, "metrics.json"))
)

def load_metrics(arm):
    with open(os.path.join(win, arm, "metrics.json")) as f:
        return json.load(f)

def canary(arm):
    p = os.path.join(win, arm, "canary.txt")
    if not os.path.exists(p):
        return None
    return dict(ln.split(" ", 1) for ln in open(p).read().splitlines() if " " in ln)

def gate(arm):
    p = os.path.join(win, arm, "gate.txt")
    if not os.path.exists(p):
        return "?"
    txt = open(p).read()
    if "gate FAIL" in txt:
        return "FAIL"
    if "gate PASS" in txt:
        return "PASS"
    return "?"

metrics = {a: load_metrics(a) for a in arms}
keys = sorted({k for m in metrics.values() for k in m})
ctrl = metrics.get(control, {})

print(f"# verdict: window={os.path.basename(win)} control={control}")
print()
print("identity (canary vs control):")
cc = canary(control)
for a in arms:
    ca = canary(a)
    if ca is None or cc is None:
        print(f"  {a}: no canary")
    else:
        ok = all(ca.get(k) == v for k, v in cc.items())
        print(f"  {a}: {'PASS' if ok else 'FAIL'}")

print()
print("gates:")
for a in arms:
    print(f"  {a}: {gate(a)}")

print()
print("| metric | " + " | ".join(arms) + " |")
print("|" + "---|" * (len(arms) + 1))
for k in keys:
    cells = []
    for a in arms:
        v = metrics[a].get(k)
        if v is None:
            cells.append("-")
            continue
        cell = f"{v:.4g}" if isinstance(v, float) else str(v)
        cv = ctrl.get(k)
        if a != control and isinstance(v, (int, float)) and isinstance(cv, (int, float)) and cv:
            cell += f" ({(v - cv) / cv * 100:+.1f}%)"
        cells.append(cell)
    print(f"| {k} | " + " | ".join(cells) + " |")
