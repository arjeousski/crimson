#!/usr/bin/env python3
"""Level-matrix benchmark for the RX 7900 XT engine: depth ladder x cache protocol x feature variants.

Why this exists (2026-12-11): the old bench (short/128k/250k, one cold run per session)
missed the shallow/inline-KV regime entirely and single-session numbers vary up to ~8%
decode / ~5% prefill across process sessions, so cross-session comparisons mislead
(see 7900xt_todo.md XT38: a -6.5% "regression" that was session noise).

Axes
----
Depth ladder (regime boundaries at ctx 262144, hot ring 65536, shallow limit 63488):
  short     ~2k     plain forms, tiny KV (sanity/load)
  long40k   ~41k    shallow/inline KV: plain kernels, no slots/sparse/top-k
  long80k   ~79k    ring + slots + one-pass top-k zone (just past the shallow limit)
  long128k  ~128k   one-pass top-k edge (limit 131072)
  long250k  ~250k   deep: sliced top-k, cold planes

Cache protocol (per workload, within one server session):
  cold          cache_prompt=false                      prefill + decode handoff
  warm          same request again, cache_prompt=true   resume + decode-warmed expert cache
  continuation  prompt + stub assistant turn + new user turn, cache_prompt=true, 128 tok

Feature variants (env/arg overlays on the serving defaults; one knob at a time):
  control  MOE_SCRATCH_POOL=1 MOE_RING_KEEP=1 (serving)
  nosp     + MOE_SCRATCH_POOL=0      (XT29 off)
  nork     + MOE_RING_KEEP=0         (XT30 off)
  notopk   + TOPK_ONE=0              (sliced top-k)
  nostage  + PF_STAGE=0              (no cold-KV staging in prefill)
  spec0    --spec 0                  (no speculation baseline)

Methodology
-----------
- Repeats are cost-aware (REPEATS): cold repeats repay prefill, so only the short
  end repeats cold (3x); warm repeats cost ~3 s of decode at any depth and run
  3x (2x at 250k) - those are the decode samples that average run-to-run noise.
- Sessions are interleaved round-robin across variants (s0: A B C, s1: A B C, ...) so
  slow drift (thermal/clock/desktop) hits all variants alike; report median + range.
- The first request after each spawn is a warmup and is discarded (the 148 tok/s
  contaminated-short failure mode).
- Every record keeps the full `timings` payload, parsed moe_cache stats, the XT39
  dma-ledger buckets (kv/prefill/moe/other PCIe bytes per request - moe includes
  prefill ring re-streaming, the dominant long-prompt traffic), and a
  rocm-smi clock/power/temp sample, so a regression localizes itself later.
- Aggregation is per cell (variant x workload x protocol x ctx): median/min/max.

Profiles
--------
  ten       DEFAULT, the 10-minute run: full depth ladder, control (serving config),
            cold+warm per workload, 2 sessions with a respawn between (~9 min)
  quick     short + long40k, control, 1 session, cold+warm           (~1 min)
  standard  opt-in, over budget: full ladder, 3 sessions, + continuation
  features  opt-in, over budget: all variants x {long40k, long80k, long128k}, 2 sessions
  full      opt-in, over budget: standard + features

Server lifecycle: by default the script spawns its own crimson-server on --port
(5807) per (variant, session), with safety checks (port free, VRAM mostly free)
so it cannot collide with llama-swap or another agent's instance. --url attaches
to an already-running server instead (control variant only, no respawn).
The serving env + cmdline are read from the llama-swap config (single source of
truth: ~/llama-swap/llama-swap.yaml, model "amd-engine/Qwen4-35B-A3B-GGUF:UD-IQ4_XS");
the previously hardcoded values remain only as a fallback if that file is unreadable.
Variant overlays (env / --spec) apply on top of the swap values.

Examples
--------
  python3 bench/bench_levels.py --dry-run --profile features
  python3 bench/bench_levels.py                    # the 10-minute run (profile "ten")
  python3 bench/bench_levels.py --profile quick    # smoke test
  python3 bench/bench_levels.py --profile standard --sessions 3   # opt-in, over budget
  python3 bench/bench_levels.py --profile features --variants control,nosp,notopk
  python3 bench/bench_levels.py --url http://127.0.0.1:5805 --profile quick
"""

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import re
import signal
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKLOADS_DIR = ROOT / "bench" / "workloads"
RESULTS_DIR = ROOT / "bench" / "results"
BINARY = ROOT / "target" / "release" / "crimson-server"
MMPROJ = pathlib.Path.home() / "models/Qwen4-35B-A3B/mmproj-BF16.gguf"
SWAP_YAML = pathlib.Path.home() / "llama-swap/llama-swap.yaml"
SWAP_MODEL = "amd-engine/Qwen4-35B-A3B-GGUF:UD-IQ4_XS"

SHORT_PROMPT = (
    "The quick brown fox jumps over the lazy dog in the quiet forest while analyzing "
    "distributed Vulkan compute shaders. "
) * 95

# name -> (prompt, max_tokens, temperature). long40k.txt is a byte-truncation of
# long128k.txt at a line boundary (143,909 B ~ 40,960 tok by the 449,725 B / 127,998 tok
# ratio); the true prompt_n is recorded per request from the server timings.
WORKLOADS = {
    "short": (SHORT_PROMPT, 200, 0.6),
    "long40k": (None, 512, 1.0),
    "long80k": (None, 512, 1.0),
    "long128k": (None, 512, 1.0),
    "long250k": (None, 512, 1.0),
}
EST_S = {"short": 11, "long40k": 28, "long80k": 44, "long128k": 61, "long250k": 121}  # one session, with repeats
# Repeats per workload: (cold, warm). Cold repeats repay the prefill, so they are
# only multiplied where that is cheap; warm repeats cost ~3 s of decode at any
# depth and multiply everywhere - they are the decode samples that average out
# run-to-run noise at the depths where a cold repeat would blow the time budget.
REPEATS = {"short": (3, 3), "long40k": (1, 3), "long80k": (1, 3),
           "long128k": (1, 3), "long250k": (1, 2)}

# Fallback serving defaults (mirror of the llama-swap yaml), used only if the
# swap config cannot be parsed. Variants overlay on top of the swap values.
BASE_ENV = {
    "PF_MAX_TOK": "2048",
    "PF_F16": "1",
    "PF_ATTN_WMMA": "1",
    "MOE_SCRATCH_POOL": "1",
    "MOE_RING_KEEP": "1",
    "PARK_BUDGET_GIB": "10",
}
VARIANTS = {
    "control": {},
    "nosp": {"env": {"MOE_SCRATCH_POOL": "0"}},
    "nork": {"env": {"MOE_RING_KEEP": "0"}},
    "notopk": {"env": {"TOPK_ONE": "0"}},
    "nostage": {"env": {"PF_STAGE": "0"}},
    "extc": {"env": {"MOE_EXT_C": "1"}},  # XT37: adopted default-ON; variant now equals control
    "kvhalf": {"env": {"KV_HOT": "32768", "MOE_TARGET_MIB": "1400"}},  # XT51: ring 64K->32K, pool ~680->~905
    "ckpt4096": {"env": {"CKPT_EVERY": "4096"}},  # XT52 route A: prompt-checkpoint interval 1024->4096
    "ckptasync": {"env": {"CKPT_ASYNC": "1"}},  # XT52 route B: staged async checkpoint drain
    "combo": {"env": {"CKPT_EVERY": "4096", "CKPT_ASYNC": "1"}},  # XT52: A+B together
    "ckpt2048": {"env": {"CKPT_EVERY": "2048"}},  # XT52: expected no-op (chunk-boundary gating)
    "spec0": {"args": ["--spec", "0"]},
}
PROFILES = {
    # The 10-minute run: full ladder, cold+warm, 2 sessions (respawn between).
    # ~2 x (5+25+45+65+125) s + 2 loads/warmups ~= 9 min. This is the default.
    "ten": dict(workloads=["short", "long40k", "long80k", "long128k", "long250k"],
                variants=["control"], sessions=2,
                protocols=["cold", "warm"]),
    "quick": dict(workloads=["short", "long40k"], variants=["control"], sessions=1,
                  protocols=["cold", "warm"]),
    # Opt-in, longer than the 10-min budget: feature attribution and continuation.
    "standard": dict(workloads=["short", "long40k", "long80k", "long128k", "long250k"],
                     variants=["control"], sessions=3,
                     protocols=["cold", "warm", "continuation"]),
    "features": dict(workloads=["long40k", "long80k", "long128k"],
                     variants=list(VARIANTS), sessions=2,
                     protocols=["cold", "warm"]),
}
MOE_LINE = re.compile(
    r"moe_cache: hits (\d+) misses (\d+) \(([\d.]+)% hit\) \| dma ([\d.]+) MiB in ([\d.]+) ms"
)
# XT39 DMA ledger ("dma ledger: kv X MiB/N prefill .. moe .. other .."), always-on
# per-request PCIe bytes by bucket. moe here INCLUDES prefill ring re-streaming,
# which dwarfs decode ensure() DMA at long prompts (~250x at 79k) - the old
# moe_cache stat alone would miss the dominant traffic entirely.
DMA_LEDGER_LINE = re.compile(
    r"dma ledger: kv ([\d.]+) MiB/(\d+) prefill ([\d.]+) MiB/(\d+) "
    r"moe ([\d.]+) MiB/(\d+) other ([\d.]+) MiB/(\d+)"
)


def load_prompt(name):
    text, gen, temp = WORKLOADS[name]
    if text is None:
        text = (WORKLOADS_DIR / f"{name}.txt").read_text()
    return text, gen, temp


def rocm_sample():
    try:
        out = subprocess.run(
            ["rocm-smi", "--showclocks", "--showpower", "--showtemp"],
            capture_output=True, text=True, timeout=20,
        ).stdout
        keep = [ln.strip() for ln in out.splitlines()
                if any(k in ln for k in ("sclk", "Average Graphics Power", "edge"))]
        return " | ".join(keep)
    except Exception as e:  # noqa: BLE001 - covariate only, never fatal
        return f"unavailable: {e}"


def vram_used_mib():
    try:
        out = subprocess.run(["rocm-smi", "--showmeminfo", "vram"],
                             capture_output=True, text=True, timeout=20).stdout
        m = re.search(r"Total Used Memory \(B\):\s*(\d+)", out)
        return int(m.group(1)) / 1048576 if m else None
    except Exception:  # noqa: BLE001
        return None


def port_busy(port):
    import socket
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def load_swap_serving():
    """(env dict, cmd tokens) for SWAP_MODEL from the llama-swap yaml.

    Minimal parser for the known shape of that file (models: -> env: "- K=V"
    list, cmd: | block with backslash continuations); no yaml dependency.
    Raises on any surprise - the caller falls back to BASE_ENV.
    """
    import shlex
    lines = SWAP_YAML.read_text().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(f'  "{SWAP_MODEL}":'))
    env, cmd_lines, mode = {}, [], None
    for ln in lines[start + 1:]:
        if re.match(r'^  "', ln):
            break
        stripped = ln.strip()
        if stripped == "env:":
            mode = "env"
            continue
        if stripped.startswith("cmd:"):
            mode = "cmd"
            continue
        if mode == "env":
            m = re.match(r'-\s*"([^"]+)"', stripped)
            if m and "=" in m.group(1):
                k, v = m.group(1).split("=", 1)
                env[k] = v
            elif stripped and not ln.startswith("      "):
                mode = None
        elif mode == "cmd":
            if stripped:
                cmd_lines.append(stripped.rstrip("\\").strip())
            elif cmd_lines:
                break
    if not env or not cmd_lines:
        raise ValueError(f"empty env/cmd parsed from {SWAP_YAML} model {SWAP_MODEL!r}")
    return env, shlex.split(" ".join(cmd_lines))


def fallback_cmd(ctx, port):
    cmd = [str(BINARY), "--ctx", str(ctx), "--kv", "q8", "--spec", "2",
           "--host", "127.0.0.1", "--port", str(port)]
    if MMPROJ.exists():
        cmd += ["--mmproj", str(MMPROJ)]
    return cmd


class Server:
    """One spawned crimson-server, or an attachment to an external one."""

    def __init__(self, args, variant, session, ctx):
        self.url = args.url or f"http://127.0.0.1:{args.port}"
        self.proc = None
        self.log_path = None
        if args.url:
            return
        used = vram_used_mib()
        if used is not None and used > 1024 and not args.force:
            sys.exit(f"refusing to spawn: {used:.0f} MiB VRAM already in use "
                     f"(another instance/agent active?) -- use --force to override")
        if port_busy(args.port) and not args.force:
            sys.exit(f"refusing to spawn: port {args.port} already listening")
        spec = VARIANTS[variant]
        try:
            swap_env, swap_cmd = load_swap_serving()
            source = f"llama-swap {SWAP_YAML} [{SWAP_MODEL}]"
        except Exception as e:  # noqa: BLE001 - fall back, but say so loudly
            print(f"WARNING: cannot parse swap config ({e}); using hardcoded fallback", flush=True)
            swap_env, swap_cmd, source = BASE_ENV, fallback_cmd(ctx, args.port), "hardcoded fallback"
        env = dict(os.environ, **swap_env, **spec.get("env", {}))
        self.serving_source = source
        self.serving_env = {k: env[k] for k in swap_env}
        cmd = [str(args.port) if t == "${PORT}" else t for t in swap_cmd]
        if "--ctx" in cmd:
            cmd[cmd.index("--ctx") + 1] = str(ctx)
        for i in range(0, len(spec.get("args", [])), 2):
            flag, val = spec["args"][i:i + 2]
            if flag in cmd:
                cmd[cmd.index(flag) + 1] = val
            else:
                cmd += [flag, val]
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%H%M%S")
        self.log_path = RESULTS_DIR / f"levels-{ts}-{variant}-s{session}-ctx{ctx}.log"
        log = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     preexec_fn=os.setsid)
        deadline = time.time() + 180
        while time.time() < deadline:
            if self.proc.poll() is not None:
                sys.exit(f"server exited early ({self.proc.returncode}); see {self.log_path}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        return
            except Exception:  # noqa: BLE001 - server not up yet
                time.sleep(2)
        sys.exit(f"server did not come up; see {self.log_path}")

    def moe_stats(self):
        """All moe_cache summary lines in the server log, in order (spawn mode)."""
        if not self.log_path or not self.log_path.exists():
            return []
        out = []
        for ln in self.log_path.read_text(errors="replace").splitlines():
            m = MOE_LINE.search(ln)
            if m:
                out.append(dict(hits=int(m.group(1)), misses=int(m.group(2)),
                                hit_pct=float(m.group(3)), dma_mib=float(m.group(4)),
                                dma_ms=float(m.group(5))))
        return out

    def dma_ledgers(self):
        """All XT39 dma-ledger lines in the server log, in order (spawn mode)."""
        if not self.log_path or not self.log_path.exists():
            return []
        out = []
        for ln in self.log_path.read_text(errors="replace").splitlines():
            m = DMA_LEDGER_LINE.search(ln)
            if m:
                g = m.groups()
                entry = {}
                for i, b in enumerate(["kv", "prefill", "moe", "other"]):
                    entry[f"{b}_mib"] = float(g[2 * i])
                    entry[f"{b}_calls"] = int(g[2 * i + 1])
                out.append(entry)
        return out

    def stop(self):
        if self.proc:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            self.proc = None


def request(url, payload, timeout=1200):
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    return data, time.time() - t0


def run_workload(server, args, variant, session, ctx, name, protocols, req_index):
    """Cold, then warm/continuation on the retained session. req_index counts
    moe_cache log lines so stats attach to the right request (warmup included)."""
    prompt, gen, temp = load_prompt(name)
    base = {"model": "qwen4", "temperature": temp, "top_p": 0.95, "top_k": 20, "seed": 1}
    records = []
    plan = []
    n_cold, n_warm = REPEATS.get(name, (1, 1))
    if "cold" in protocols:
        plan += [("cold", dict(messages=[{"role": "user", "content": prompt}],
                               max_tokens=gen, cache_prompt=False, **base))] * n_cold
    if "warm" in protocols:
        plan += [("warm", dict(messages=[{"role": "user", "content": prompt}],
                               max_tokens=gen, cache_prompt=True, **base))] * n_warm
    if "continuation" in protocols:
        plan.append(("continuation", dict(
            messages=[{"role": "user", "content": prompt},
                      {"role": "assistant", "content": "Understood."},
                      {"role": "user", "content": "Continue briefly."}],
            max_tokens=128, cache_prompt=True, **base)))
    for proto, payload in plan:
        data, wall = request(server.url, payload)
        rec = {"variant": variant, "session": session, "ctx": ctx, "workload": name,
               "protocol": proto, "wall_s": round(wall, 2),
               "serving_source": getattr(server, "serving_source", "external (--url)"),
               "rocm": rocm_sample()}
        t = data.get("timings", {})
        rec["timings"] = t
        rec["prompt_tokens"] = t.get("prompt_n")
        rec["cached_tokens"] = (data.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        rec["prefill_tok_s"] = t.get("prompt_per_second")
        rec["decode_tok_s"] = t.get("predicted_per_second")
        rec["ttft_ms"] = t.get("ttft_ms")
        rec["median_round_ms"] = (t.get("round_ms") or {}).get("median")
        rec["host_us"] = t.get("host_us") or {}
        rec["resume"] = t.get("resume")
        rec["rounds"] = t.get("rounds")
        stats = server.moe_stats()
        if req_index < len(stats):
            rec["moe"] = stats[req_index]
        req_index += 1
        records.append(rec)
        print(f"[{variant} s{session}] {name}/{proto}: prefill={rec['prefill_tok_s']} "
              f"decode={rec['decode_tok_s']} ttft_ms={rec['ttft_ms']} "
              f"moe_misses={(rec.get('moe') or {}).get('misses')}", flush=True)
    return records, req_index


def binary_sha256_16(spec):
    """First 16 hex chars of sha256 for a server binary given as a cmd token.

    Resolves absolute paths, bare names on PATH, and repo-relative paths; returns
    None when the binary cannot be located (e.g. --url attach to an external server).
    """
    path = None
    if os.path.isabs(spec) and os.path.isfile(spec):
        path = spec
    else:
        found = shutil.which(spec)
        if found:
            path = found
        elif (ROOT / spec).is_file():
            path = str(ROOT / spec)
    if not path:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def git_info():
    """HEAD commit + branch of the repo this harness lives in; 'unknown' on failure."""
    def _run(*a):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True,
                                  text=True, timeout=5).stdout.strip() or "unknown"
        except Exception:  # noqa: BLE001 - git missing or not a repo
            return "unknown"
    return {"commit": _run("rev-parse", "HEAD"),
            "branch": _run("rev-parse", "--abbrev-ref", "HEAD")}


def summarize(records, out_base, config=None):
    cells = {}
    for r in records:
        key = (r["variant"], r["ctx"], r["workload"], r["protocol"])
        cells.setdefault(key, []).append(r)

    def agg(rows, field):
        vals = [r[field] for r in rows if isinstance(r.get(field), (int, float))]
        if not vals:
            return "-"
        return f"{statistics.median(vals):.1f} [{min(vals):.1f}..{max(vals):.1f}] n={len(vals)}"

    lines = [f"# Level-matrix benchmark ({out_base.name})", ""]
    if config:
        g = config.get("git", {})
        lines += ["## Run configuration",
                  f"- git: {g.get('commit', '?')} ({g.get('branch', '?')})",
                  f"- profile={config.get('profile')} ctx={config.get('ctx')} port={config.get('port')} "
                  f"sessions={config.get('sessions')} protocols={','.join(config.get('protocols', []))} "
                  f"variants={','.join(config.get('variants', []))}",
                  f"- serving source: {config.get('serving_source')}"]
        if config.get("binary"):
            lines.append(f"- binary: {config['binary']} (sha256:{config.get('binary_sha256_16')})")
        if config.get("server_cmd"):
            lines.append("- server cmd: " + " ".join(config["server_cmd"]))
        if config.get("serving_env"):
            lines.append("- serving env: " + " ".join(f"{k}={v}" for k, v in
                                                       sorted(config["serving_env"].items())))
        overlays = {v: o["env"] for v, o in config.get("variant_overlays", {}).items() if o.get("env")}
        if overlays:
            lines.append("- variant env overlays: " +
                         "; ".join(f"{v}={json.dumps(e)}" for v, e in overlays.items()))
        if config.get("note"):
            lines.append(f"- note: {config['note']}")
        lines.append("")
    lines += ["variant | ctx | workload | protocol | prompt tok | prefill tok/s | decode tok/s | "
              "TTFT s | median round ms | trunk_wait us | misses | ensureDMA ms | "
              "ledger moe MiB | ledger kv MiB | ledger other MiB",
              "---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (variant, ctx, workload, proto), rows in sorted(cells.items()):
        def host(key):
            vals = [r["host_us"].get(key) for r in rows if isinstance(r["host_us"].get(key), (int, float))]
            return f"{statistics.median(vals):.0f}" if vals else "-"
        misses = [r["moe"]["misses"] for r in rows if r.get("moe")]
        dma = [r["moe"]["dma_ms"] for r in rows if r.get("moe")]

        def led(bucket):
            vals = [r["dma_ledger"][f"{bucket}_mib"] for r in rows if r.get("dma_ledger")]
            return f"{statistics.median(vals):,.0f}" if vals else "-"
        pt = rows[0]["prompt_tokens"]
        lines.append(
            f"{variant} | {ctx} | {workload} ({pt:,}) | {proto} | {pt:,} | "
            f"{agg(rows, 'prefill_tok_s')} | {agg(rows, 'decode_tok_s')} | "
            f"{agg(rows, 'ttft_ms')} | {agg(rows, 'median_round_ms')} | {host('trunk_wait')} | "
            f"{statistics.median(misses):.0f}" if misses else
            f"{variant} | {ctx} | {workload} ({pt:,}) | {proto} | {pt:,} | "
            f"{agg(rows, 'prefill_tok_s')} | {agg(rows, 'decode_tok_s')} | "
            f"{agg(rows, 'ttft_ms')} | {agg(rows, 'median_round_ms')} | {host('trunk_wait')} | -")
        if misses:
            lines[-1] += f" | {statistics.median(dma):.1f}"
        lines[-1] += f" | {led('moe')} | {led('kv')} | {led('other')}"
    pf_max = max((r["dma_ledger"]["prefill_mib"] for r in records if r.get("dma_ledger")),
                 default=0.0)
    if pf_max > 0:
        lines.append(f"\nNote: ledger prefill bucket max {pf_max:,.0f} MiB (nonzero: prefill-phase PCIe traffic present).")
    elif any(r.get("dma_ledger") for r in records):
        lines.append("\nNote: ledger prefill bucket is 0 throughout (prefill-phase copies are intra-card by design).")
    else:
        lines.append("\nNote: no XT39 dma-ledger lines parsed (binary predates XT39, or DMA_LEDGER=0).")
    out_base.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(f"\nSaved {out_base}.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", choices=list(PROFILES) + ["full"], default="ten")
    ap.add_argument("--workloads", help="comma list, overrides profile")
    ap.add_argument("--variants", help="comma list, overrides profile")
    ap.add_argument("--protocols", help="comma list cold,warm,continuation")
    ap.add_argument("--sessions", type=int, help="override profile session count")
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--port", type=int, default=5807)
    ap.add_argument("--url", help="attach to running server (control only, no spawn)")
    ap.add_argument("--force", action="store_true", help="spawn despite busy port/VRAM")
    ap.add_argument("--dry-run", action="store_true", help="print matrix + estimate, exit")
    args = ap.parse_args()

    if args.profile == "full":
        profs = [PROFILES["standard"], PROFILES["features"]]
        workloads = list(dict.fromkeys(w for p in profs for w in p["workloads"]))
        variants = list(VARIANTS)
        sessions = args.sessions or 2
        protocols = ["cold", "warm", "continuation"]
    else:
        p = PROFILES[args.profile]
        workloads = p["workloads"]
        variants = p["variants"]
        sessions = args.sessions or p["sessions"]
        protocols = p["protocols"]
    if args.workloads:
        workloads = args.workloads.split(",")
    if args.variants:
        variants = [v for v in args.variants.split(",") if v in VARIANTS]
    if args.protocols:
        protocols = args.protocols.split(",")
    if args.url and variants != ["control"]:
        sys.exit("--url mode supports the control variant only (env variants need a respawn)")

    cells = sessions * len(variants) * len(workloads)
    est = sum(EST_S[w] for w in workloads) * sessions * len(variants) * (len(protocols) / 2) + sessions * len(variants) * 15
    print(f"profile={args.profile} ctx={args.ctx} sessions={sessions} (interleaved)")
    print(f"variants={variants}\nworkloads={workloads}\nprotocols={protocols}")
    print(f"cells={cells} requests~{cells * len(protocols)} est~{est / 60:.0f} min (excl. loads)")
    if args.dry_run:
        try:
            env, cmd = load_swap_serving()
            print(f"swap serving: env={env}")
            print(f"swap serving: cmd={cmd}")
        except Exception as e:  # noqa: BLE001
            print(f"swap serving: UNPARSEABLE ({e}); spawn would use hardcoded fallback")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_base = RESULTS_DIR / f"levels-{args.profile}-{ts}"
    jsonl = out_base.with_suffix(".jsonl")

    # Capture the exact run configuration into the artifacts so each result file is
    # self-describing (binary identity, CLI args, serving env) -- regression hunting
    # must not require reconstructing config from yaml backups / window scripts.
    config = {
        "_kind": "config",
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "harness": pathlib.Path(__file__).name,
        "git": git_info(),
        "profile": args.profile,
        "ctx": args.ctx,
        "port": args.port,
        "sessions": sessions,
        "protocols": protocols,
        "workloads": workloads,
        "variants": variants,
    }
    if args.url:
        config.update({"serving_source": f"external (--url {args.url})", "url": args.url,
                       "binary": None, "binary_sha256_16": None, "server_cmd": None,
                       "serving_env": None,
                       "note": "--url attaches to an external server; its binary/env/args are not captured"})
    else:
        try:
            swap_env, swap_cmd = load_swap_serving()
            source = f"llama-swap {SWAP_YAML} [{SWAP_MODEL}]"
        except Exception as e:  # noqa: BLE001 - mirror Server's fallback, but say so
            swap_env, swap_cmd, source = BASE_ENV, fallback_cmd(args.ctx, args.port), "hardcoded fallback"
        config.update({"serving_source": source, "url": None,
                       "binary": swap_cmd[0] if swap_cmd else None,
                       "binary_sha256_16": binary_sha256_16(swap_cmd[0]) if swap_cmd else None,
                       "server_cmd": swap_cmd, "serving_env": swap_env})
    config["variant_overlays"] = {v: {"env": VARIANTS[v].get("env", {}),
                                      "args": VARIANTS[v].get("args", [])} for v in variants}
    with open(jsonl, "w") as f:
        f.write(json.dumps(config) + "\n")
    records = []

    for s in range(sessions):
        for variant in variants:
            server = Server(args, variant, s, args.ctx)
            try:
                # Warmup (discarded): absorbs load + first-touch contamination.
                _, gen, temp = load_prompt("short")
                request(server.url, {"model": "qwen4",
                                     "messages": [{"role": "user", "content": SHORT_PROMPT}],
                                     "max_tokens": 8, "temperature": 0,
                                     "cache_prompt": False,
                                     "chat_template_kwargs": {"enable_thinking": False}})
                req_index = 1  # warmup produced moe_cache line 0
                for w in workloads:
                    recs, req_index = run_workload(server, args, variant, s, args.ctx,
                                                   w, protocols, req_index)
                    records.extend(recs)
                    with open(jsonl, "a") as f:
                        for r in recs:
                            f.write(json.dumps(r) + "\n")
                # moe stats are parsed after the fact from the log (request-time
                # reads may lag behind buffered stdout); the final parse wins.
                stats = server.moe_stats()
                ledgers = server.dma_ledgers()
                srv_recs = [r for r in records if r["variant"] == variant and r["session"] == s]
                for i, r in enumerate(srv_recs):
                    if i + 1 < len(stats):
                        r["moe"] = stats[i + 1]
                    if i + 1 < len(ledgers):
                        r["dma_ledger"] = ledgers[i + 1]
                with open(jsonl, "w") as f:
                    f.write(json.dumps(config) + "\n")
                    for r in records:
                        f.write(json.dumps(r) + "\n")
            finally:
                server.stop()
    summarize(records, out_base, config)
    print(f"Saved {jsonl} ({len(records)} records)")


if __name__ == "__main__":
    main()
