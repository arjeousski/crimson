# Cache-reuse replay test (XT83 lineage)

Independent harness for measuring prefix-cache reuse under **real agent traffic patterns**:
fixtures are extracted from actual pi session logs, so request bodies, context growth, and
turn structure are exactly what agents send locally — not synthetic documents.

## Why

Synthetic one-shot giant-seed tests (XT83 v1/v2) were rejected as unrepresentative, and a
4-slot interleaved replay on RAM-starved host memory measured 8–32 s turns vs the 0.4–1.8 s
medians real pi sessions get — same engine, different point on the restore-cost curve
(available RAM dominates: host-cache planes come ~1:1 out of available RAM;
`available ≈ 18.5 GiB − host_total_bytes` on the 62 GiB box). This harness exists to
iterate replay conditions until measured speeds match native pi-session speeds —
**converged 2026-12-15 (iteration 3): 92% reuse, reused-turn prompt_ms med 63–74 ms vs
native hit-path 366+ ms, whole window ~2 min.**

## Components

| file | runs where | purpose |
|---|---|---|
| `extract_fixtures.py` | wherever pi session logs live (Windows/WSL/box) | session JSONL → `fixtures.json` (message stream + per-turn boundaries with est. token sizes) |
| `replay_test.py` | box (needs server + `/proc/meminfo`) | replays fixture turn-ranges in the **native chain pattern** (each turn's prompt = previous prompt + this run's generated reply + next captured user message); RAM guard aborts slots below `--guard-gib` |
| `analyze_replay.py` | box | joins records with round-log first lines (`prompt_ms`/`reused`/`prefix`), grades vs native baseline; workflow-agnostic (globs `results-*.jsonl`) |
| `run_window.sh` | box | GPU lock → stderr capture → resource sampler → workflows → health checks → verdict |

## Workflow tiers (built-in specs in `replay_test.py`)

- **fast1 / fast2** (default) — two slots × ~12 turns, short ranges (≤12k / ≤25k tok),
  run **sequentially** (`--seq`, agent-like handoff). ~45–60 s per workflow; the pair fits
  the 5-min total budget. This is the standard loop.
- **w1** — four slots, all end <64k tokens (handed fast path)
- **w2** — two small + two crossing 64k (mixed)
- **w3** — two large (>90k) + two small (large-dominant pressure)
- **contend** — four real fixture histories at 25–70k tokens: the user-scale
  saturation spec (reproduces the Dec-15 eviction cascade at cap 6; 4 slots,
  pacing 1–2 s, `--max-turns` caps depth)

Deep tiers run concurrently by default and take 10–30+ min; they measure contention
behavior, not hit-path speed. Each slot = a contiguous turn range of one captured
conversation. Inter-turn pacing: fast tier 1–2 s, deep tiers 3–10 s (compressed agent
rhythm). `max_tokens=48` — the metric of interest is prompt processing, not decode
(decode is covered by `bench_levels.py`).

### Why chained history matters

The engine live-resumes a sequence when the previously-fed tokens (prompt **+ generated
reply**) are a strict prefix of the new prompt (`resume.rs`: `sess.fed <= same`). Real pi
traffic always satisfies this because each turn re-sends the assistant's actual previous
reply. Replaying captured history *without* the generated replies breaks the chain at the
previous prompt end; resume then depends on checkpoints surviving at that exact position,
and sessions whose checkpoints didn't survive re-prefill **every** turn (`reused=0` even
though `prefix` matches — measured 2026-12-15). The driver therefore appends each run's
own generations to the history, replacing captured assistant replies.

## Running

```bash
# standard budget loop (~2 min total, fast1+fast2 sequential)
FIXTURES=~/xt-probes/fixtures-agent.json bash run_window.sh

# deep mode (full tiers, 4 slots concurrent; pair with long timeouts)
REPLAY_MAX_TURNS=35 REPLAY_SLOTS=0,1,2,3 REPLAY_PACING_MIN=3 REPLAY_PACING_MAX=10 \
  REPLAY_SEQ_FLAG= bash run_window.sh w1 w2 w3
```

Preconditions: serving healthy; GPU lock free (`~/xt-probes/gpu-window.sh status`);
box RAM fresh-ish (a restart clears host-cache residue — see iteration log). Env knobs:
`REPLAY_GUARD_GIB`, `FIXTURES`, `SCRIPTS`, `REPLAY_MAX_TURNS`, `REPLAY_SLOTS`,
`REPLAY_PACING_MIN/MAX`, `REPLAY_SEQ_FLAG` (empty = concurrent).

## Native baseline (measured 2026-12-14/15 round-log, real pi traffic)

| bucket | prompt_ms med | reuse |
|---|---|---|
| <10k | ~366 ms | 59% |
| 10–32k | ~1741 ms | 96% |
| 32–64k | ~1843 ms | 87% |
| 64–128k | ~628 ms | 85% |
| >128k | ~392 ms | 91% |

**Acceptance ("similar speed as native pi session")**: per workflow, turn-reuse ≥ 80%
AND reused-turn `prompt_ms` median ≤ 2000 ms. Overall ITERATION PASS when every executed
workflow passes. Tails (20–105 s) in the native data are RAM-pressed moments — the test
must run from fresh RAM to be comparable.

## Iteration log

| # | date | conditions | result | changes |
|---|---|---|---|---|
| 0 | 2026-12-15 | synthetic v2 (pre-harness) | W1 clean; W2 backend OOM death | led to RAM guard + host-cache cap |
| 0b | 2026-12-15 | replay, cap 16, available 2.7–5 GB | W1 80% reuse / 0.7 s walls ✓; W2 15.5 s prompt_ms ✗; W3 aborted | RAM-starved: every turn = switch+restore tail |
| 1 | 2026-12-15 | full tiers w1+w2+w3, cap 12, 4 slots concurrent, guard 3 GiB | w1 **PASS** (88% reuse, 0.8 s walls); w2/w3 wall FAIL (med 20/35 s) but prompt_ms medians native (295–616 ms); w3 47% misses | eviction-driven cold re-prefills serialize through the single KV slot → queueing; hit path confirmed native-class |
| 1b | 2026-12-15 | quick probe: 1 slot × 5 turns, pacing 1–2 s (46 s total) | reuse 60% (small-N artifact: cold turn0 = 20% of denominator), pms med 254 ms ✓ | smoke-scale runs need N≥20 for the reuse gate to mean anything |
| 2 | 2026-12-15 | fast1/fast2 tiers added (2 slots × 12 turns, ≤12k/25k tok), concurrent (~80 s/wf) | reuse 33%/25% FAIL — but pms med 15–21 ms + walls 0.5–0.8 s: hits native-class, misses = full re-prefill at ~3,000 tok/s | concurrent interleaving thrashes the shelf (LRU evicts one session → cold every turn); analyzer fixed to glob `results-*.jsonl` |
| 2b | 2026-12-15 | same, `--seq` sequential | reuse 38%/21% FAIL — sessions without surviving checkpoints re-prefill every turn despite `prefix` matching (`reused=0`) | root cause: captured history skips generated replies → prefix chain broken → live-resume impossible; checkpoint-dependent resume unreliable |
| 3 | 2026-12-15 | **chained history** (generated replies appended to next prompt = native pi pattern), `--seq`, fast1+fast2, window `cache-reuse-20261215-103046` | **PASS** — reuse 92%/92%, reused pms med 74/63 ms, wall med 0.3 s / max 0.5 s, 0 errors, total window 1 m 45 s | driver chains generations; fast sequential mode is the standard loop |
