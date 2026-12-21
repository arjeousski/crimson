#!/usr/bin/env python3
"""Benchmark runner for RX 7900 XT (short, long128k, long250k) with JSON/Markdown logging."""

import argparse
import datetime
import json
import pathlib
import subprocess
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKLOADS_DIR = ROOT / "bench" / "workloads"
RESULTS_DIR = ROOT / "bench" / "results"

SHORT_PROMPT = (
    "The quick brown fox jumps over the lazy dog in the quiet forest while analyzing "
    "distributed Vulkan compute shaders. "
) * 95


def git_rev() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def run_one(url: str, model: str, name: str, prompt: str, max_tokens: int, temp: float) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.95,
        "top_k": 20,
        "seed": 1,
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as resp:
        data = json.loads(resp.read())
    wall_s = time.time() - t0
    t = data.get("timings", {})
    r = t.get("round_ms", {})
    h = t.get("host_us", {})
    return {
        "workload": name,
        "prompt_tokens": t.get("prompt_n"),
        "predicted_tokens": t.get("predicted_n"),
        "prefill_tok_s": round(t.get("prompt_per_second", 0.0), 2),
        "decode_tok_s": round(t.get("predicted_per_second", 0.0), 2),
        "ttft_s": round(t.get("ttft_ms", 0.0) / 1000.0, 2),
        "median_round_ms": round(r.get("median", 0.0), 2),
        "trunk_wait_us": round(h.get("trunk_wait", 0.0), 1),
        "ple_us": round(h.get("ple", 0.0), 1),
        "wall_s": round(wall_s, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:5805", help="Server base URL")
    ap.add_argument("--model", default="qwen4", help="Model name in request payload")
    ap.add_argument(
        "--workloads",
        nargs="+",
        default=["short", "long128k", "long250k"],
        choices=["short", "long128k", "long250k"],
    )
    ap.add_argument("--tag", default="", help="Optional label for result files")
    args = ap.parse_args()

    rev = git_rev()
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = f"-{args.tag}" if args.tag else ""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    for w in args.workloads:
        if w == "short":
            res = run_one(args.url, args.model, "short", SHORT_PROMPT, 200, 0.6)
        else:
            prompt = (WORKLOADS_DIR / f"{w}.txt").read_text()
            res = run_one(args.url, args.model, w, prompt, 512, 1.0)
        results.append(res)
        print(json.dumps(res), flush=True)

    out_base = RESULTS_DIR / f"7900xt-{rev}-{ts}{suffix}"
    summary = {"commit": rev, "timestamp": ts, "url": args.url, "results": results}
    out_base.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        f"# 7900 XT Benchmark ({rev}, {ts})",
        "",
        "| Workload | Prompt tokens | Prefill | Decode | TTFT | Median round |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        lines.append(
            f"| {r['workload']} | {r['prompt_tokens']:,} | {r['prefill_tok_s']:.1f} tok/s | "
            f"{r['decode_tok_s']:.1f} tok/s | {r['ttft_s']:.2f} s | {r['median_round_ms']:.2f} ms |"
        )
    out_base.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(f"Saved {out_base}.json and {out_base}.md")


if __name__ == "__main__":
    main()
