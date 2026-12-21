# Window conventions — standardized A/B test windows

Every GPU window (deploy, mechanism A/B, workflow test) follows this layout so
results stay comparable across windows and attributable per mechanism. The
measurement *design* (suites, arms, gates, pass criteria) lives in
`docs/kv-moe-test-plan.md`; this file is the execution template.

## Layout

```
~/xt-probes/<suite>-<YYYYMMDD-HHMMSS>/
  plan.txt            # arms, binary shas, knob deltas (run_arm.sh appends itself)
  precache.json       # phase-0 warmup responses (uniform page-cache warmth)
  resources.csv       # RAM/VRAM sampler output (resources_sampler.sh)
  rollback-bin        # serving binary as found, before any swap (restore_main.sh input)
  <arm>/
    bin-sha.txt       # first 16 hex of the arm binary sha256
    server.log        # standalone backend stderr (or SSE capture for :8080 arms)
    warmup.json       # readiness hello response
    driver.log        # driver stdout/stderr
    canary.txt        # greedy identity hashes (canary.py)
    gate.txt          # liveness verdicts (run_arm.sh appends)
    metrics.json      # flat numeric/string dict the driver writes (verdict.py input)
    payload-*.json    # raw request/response captures (optional, drivers that need them)
  verdict.txt         # verdict.py output: identity, gates, metrics table with deltas
  restore-smoke.json  # restore_main.sh evidence (sha + health + smoke)
```

Suite prefixes: `s0-` (single-agent regression), `k<n>-` (KV storage),
`m<n>-` (MoE pins), `c-` (concurrency/contend), `r-` (pressure drills),
`<feat>-deploy-` (serving swaps), `ab-` (binary A/Bs outside suites).

## The standard arm sequence

1. **Lock** (`gpu-window.sh acquire`) + chat post with box time, arms, and the
   one question the window answers.
2. **Snapshot** live serving: `env_parity.py <main-pid> <win>/serving-env.txt
   <win>/serving-cmdline.txt`; copy rollback binary; record sha.
3. **Precache** (phase 0): one tiny hello against the standalone/test entry
   before the first arm, so every arm (including the first) starts with warm
   page cache.
4. **Per arm** (`run_arm.sh`): spawn standalone on :5805 with parity env +
   the arm's single knob delta, readiness via `/health` status + warmup
   hello (deferred load — `loaded:false` while idle is normal), run driver,
   assert `GATE_PATTERN` liveness line in `server.log`, kill by port, wait
   for VRAM <1 GiB before the next arm.
5. **Canary per arm** (`canary.py`): greedy fixed prompts, sha256 per prompt.
6. **Verdict** (`verdict.py <win> <control-arm> > verdict.txt`): identity
   PASS/FAIL vs control, gate status, metrics table with % deltas.
7. **Restore** (`restore_main.sh`): rollback binary back in place
   (rm-then-copy), backend killed by port, swap respawns, sha + health +
   smoke verified. Release lock, post verdict summary to chat.

## Hard rules (learned the expensive way)

- **One variable per arm.** Binary-vs-binary arms are only interpretable after
  the Suite 0 regression gate on single-agent workloads.
- **Liveness or it didn't happen.** A knob arm whose log line never fired
  (e.g. a binary predating the knob) measures the control repeatedly — the
  `GATE_PATTERN` check exists because this already happened once (XT72.6).
- **Geometry pinned** for MoE arms: `MOE_SLOTS_MAX=578` (slot counts jitter
  ±1–2 with load-time VRAM budget otherwise). Record geometry lines per arm.
- **Interleaved, order-swapped passes** (REPS=5 × 2, medians pooled). Single
  cold runs are not evidence; decode session variance is ±5–8%.
- **RAM guard:** start standalone work only with main unloaded *and*
  MemAvailable >20 GiB; sample `resources.csv` throughout; abort a window
  pattern that drives available RAM <3 GiB. Never run two engines'
  worth of VRAM concurrently — kill main first, and remember swap lazy
  respawn: use the test entry deliberately or pause, never both engines live.
- **Kill by port/pid bracket patterns**, never bare `pkill -f` matching your
  own SSH command line. Binary swaps: `rm -f` target first, restore rollback
  at window end, verify `/proc/<pid>/exe` sha.
- **GPU scenario tests stay ignored by default** (`cargo test` without
  `--ignored` must pass without a card). Standalone test binaries that need
  real VRAM run only inside a locked window with main unloaded — never
  alongside serving.


## GPU scenario test windows (`cargo test --ignored`)

GPU scenario tests (e.g. `cargo test -p engine --lib -- --ignored --test-threads=1` — 17 ignored
lib tests incl. 8 `switch.rs` KV park/restore scenarios) are **neither A/B arms nor deploys**: each
builds a full decoder (~3.3 GiB device), so they need a **locked window with main unloaded**, run
sequentially (never concurrent). They use no standalone :5805 server — there is no HTTP arm to drive.

Sequence: lock → snapshot (`env_parity.py` + copy `rollback-bin`) → kill main by port → wait VRAM
<1 GiB → **active quiet-verify** (round-log delta == 0 AND VRAM stable-low over ~40 s; abort cleanly
if anything reloads main — see the lazy-respawn rule above) → pre-test VRAM guard → run → classify
`OutOfBudget` panics as environmental (VRAM collision), not a code bug → restore via `restore_main.sh`
→ release lock.

Agents have no sudo, so swap cannot be paused directly; quiet-verify + the pre-test guard are the
no-sudo substitute. :8080 is idle during a blocked inline call, so one blocking window call keeps the
card to yourself (verified 2026-12-15: round-log delta = 0 over 20 s idle).

## Window script discipline (recorded 2026-12-15 after an invalid C==M window)

- **Immutable arm binaries**: copy each arm's binary into the window dir at
  start (`<WIN>/<arm>/bin` or a staged path) and sha-record it in plan.txt.
  Never point an arm at `target/release/crimson-server` — it is shared and
  mutable (rescues/deploys swap it mid-window). **Assert sha(control) !=
  sha(candidate) before running any arm; abort on collision.** A window that
  compares a binary to itself produces perfectly identical canaries and must be
  discarded, not reported.
- **Live, timestamped output**: every script logs `[$(date +%H:%M:%S)]` step
  lines and results as they happen; driver output is `tee`d (run_arm.sh does
  this now). Callers never pipe window runs through `tail`/`head` — the full
  timeline is the evidence.
- **One blocking call per window**: live progress goes to `<WIN>/window.log`
  (tailable on the box); chat-side streaming would send :8080 traffic that
  respawns main mid-window.
- **Interrupt recovery**: if a window call is interrupted, the trap releases the
  lock but children may orphan; before rerunning verify lock state, main
  pid/binary sha, `target/release` sha, and stray procs — and post to
  AGENT-CHAT.md so rescuers and rerunners don't collide.
