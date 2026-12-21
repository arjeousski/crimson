# Why these layers, and why these experts

Two selection decisions shape everything about how this fork fits a 35B-A3B MoE
model onto a 20 GiB card: **which layers spill to host RAM**, and **which experts
get pinned resident**. Both are measured, not guessed — this note records the
evidence and the reasoning, in plain terms. It describes the selection live in
`main` today; alternatives that were evaluated but not adopted are recorded
inline, and raw probe data lives on the `dev-records` branch.

## 1. Which layers spill to host RAM: [15, 19, 20, 24]

The model has 41 MoE blocks (40 trunk + MTP). All of them cannot fit in 20 GiB
alongside the dense weights and KV cache, so some layers' routed experts live in
host RAM and are cached on the GPU on demand (the MoE pool). Which layers?

**The sparsest ones.** Spilling a layer is cheap when, per token, it only *uses*
a small, stable subset of its 256 experts — the GPU cache then holds the working
set and rarely fetches. The `expert_skew` example measures exactly that per layer
(unique experts touched, and what share of touches the top-64/128/192 experts
carry) by running the engine's own routing over sample text. The result is a
fixed residency priority hardcoded in `weights/plan.rs` (`SPARSE_SPILL_ORDER`):
the MTP block stays resident first, unlisted layers next, and the listed sparse
layers are placed last — so when the byte budget runs out, they spill first, in
this order:

```
19 → 24 → 20 → 15 → 27 → 16 → 10 → 31 → 6 → 28 → 7 → 32 → 25 → 33 → 34
```

How many actually spill is decided by the byte budget at load (`plan_with_budget`):
at serving geometry (262K context, 64K hot KV ring) the budget admits everything
except the first four — **[15, 19, 20, 24]**, each ~417 MiB of experts in host RAM.
A tighter budget (smaller card, larger reserve) spills the next names on the list;
a roomier one spills fewer. Nothing about the set is special-cased to these four
numbers — the order is the decision, the budget is the cutoff. The set was
confirmed independently with forced-spill A/B probes (XT13: `{15, 19, 20, 24}`
confirmed as the static-keep set).

Within the spilled four, roles split by prefill behaviour:

- **Layers 20/24 are "ring-kept."** During prefill their experts are streamed
  through a 2-slot ring anyway; ring-keep registers the last ring load permanently
  (`MOE_RING_KEEP=1`), so decode starts with all 512 of their experts resident —
  free, because the copies already happened.
- **Kept-pair choice: evaluated, unchanged.** `bench/analyze_skew.py` evaluates
  every kept-pair choice under the 579-slot budget (kept layers fully resident,
  remaining slots spent on greedy-marginal pins) over the probe histograms: the
  current pair is optimal on aggregate touches (83.0 % covered; runner-up {15,20}
  at 82.2 %), though kept-layer curves there are approximations (their probe rows
  are reseed-distorted) and the ranking is within a few points. No pair change was
  adopted; the analyzer remains the tool for re-evaluation if ring geometry or
  traffic changes.
- **Per-request churn: a different objective, also evaluated.** Static touch
  coverage counts a pinned expert's every touch; DMA cost is driven by *distinct*
  experts per request and by working sets that overflow the shared extension pool
  (those experts evict and re-miss repeatedly within one request). The analyzer's
  per-request estimates (compulsory misses + overflow beyond the ~142 extension
  slots) rank {15,20} and {15,24} ahead of the current pair (miss/req ~161–163 vs
  ~179; overflow ~52 vs ~69): L15 has the broadest working set (~160 distinct per
  request), so keeping it fully resident would remove the worst thrash at a ~1pp
  static-coverage cost. Neither objective motivated a reorder — which one matters
  is a decode-latency question, and the measured deltas were within analyzer noise.
- **Prefill DMA spacing: a property of the spill set.** With two ping-pong ring
  slots, a layer's copy can only start once the layer that previously used its slot
  finishes, so the head start equals the compute time of the layers in between (the
  slot's reuse distance). For {15,19,20,24} both reuse distances are 5 layers
  (~83 ms at shallow-chunk pace → ~5.0 GB/s needed to stay hidden; deep chunks are
  slower per layer and correspondingly easier). Sets that swap one member for a
  farther-out layer (e.g. {10,15,20,24}, {15,19,24,28}) reach ~2.8 GB/s worst-case
  — a trade against the sparsity order that picked the set. No name was moved; the
  analyzer prints spacing for current + single-swap candidates (coverage for
  swapped-in layers needs their histograms, which the skew probe only emits for
  spilled layers).
- **Layers 15/19 are the cold two.** They are not ring-copied, start every request
  with nothing resident, and re-miss their hottest experts on every request. That
  is the problem the pin table (below) exists to solve.

## 2. Which experts get pinned: the hottest 67 (+38)

**Method.** A probe (`MOE_PREFIX_SKEW`) recorded, per request, how often decode
actually *touched* each expert in layers 15/19 (frequency-counter deltas between
prefill boundaries), over two windows × five requests (short/long prompts,
cache off, fixed seeds → deterministic routing) at serving geometry. Aggregating
the three distinct prompts gives a stable popularity ranking per layer.

**Findings that drove the choice:**

- Expert hotness has **nothing to do with expert ID number**. The first 34 IDs
  carry only 9–13% of touches (below the ~13% a random 34-subset would carry);
  the 8 ID-buckets are flat. Any scheme based on "first N experts" (positional
  prefixes) is dominated by random — the table must name experts by measured
  popularity, which is what `slot_of` allows (any expert → any slot, no weight
  permutation needed).
- The hot set is **stable across prompts**: the top-8 experts are identical on
  every prompt, and every one of the top-34 is touched by *every* request (34/34,
  both layers, every row). A static table built offline is therefore accurate —
  it isn't fitting noise. *(Scope caveat: within that derivation corpus only —
  see "Per-workload sensitivity" below.)*
- Concentration is high: the **top-34 experts carry 64–72% of all touches** in
  their layer (top-64: 86–92%). 34 experts per layer is the knee: it converts
  ~67 first-touch misses per request into hits (≈ −22% of the ~310 total misses)
  for 111 MiB of reserved slots.

**Why 34 + 33 and not 67 + 0:** measured touches tie the all-in-one-layer split,
and spreading across both cold layers hedges per-layer drift (a prompt mix that
leans on L19 still finds its hot set resident). Pins are placed hot-first, so a
tighter slot budget degrades to the best partial set automatically.

**The extension band (+38).** Ranks 35–55 (L15) and 34–50 (L19) were added later
(XT77): greedy-merge aggregate coverage rises 66.4% → 81.9% of cold touches, and
all 38 added experts are still touched on every request (~40–56 touches each in
samples). They register **once at request end** (`MOE_PIN_EXT=2`, ~62 MiB one-shot
DMA): the original per-chunk registration was measured as a regression
(+395 ms TTFT @128K from re-copying at every chunk boundary) and was removed.

**Safety properties of the table:**

- Pins are *seeded* hot (freq 8, tier-1) but remain **evictable** — if traffic
  shifts and a pinned expert goes cold, the LFU picker can still evict it; earned
  frequency then dominates. The table is a strong prior, not a lock.
- Re-registration after each prefill is **eviction-aware**: ownership is
  snapshotted before the wipe, and only pins whose slot was actually clobbered
  are re-copied (metadata-only otherwise). An early build that skipped this
  corrupted output under eviction pressure (XT67 bug, fixed same-day) — the
  current mechanism is canary-verified at a completely full pool.
- Because the set is compile-time, a model revision or a very different traffic mix
  should re-derive it: re-run the `MOE_PREFIX_SKEW` probe on the new workload and
  regenerate the table in `moe_static_pin.rs`. The probe windows and raw histograms
  are recorded on the XT67 card and XT77 (both on the `dev-records` branch).

## Summary

| Decision | Rule | Evidence |
| --- | --- | --- |
| Spill layers | Sparsest-first residency priority; byte budget picks the cutoff (4 at serving geometry) | `expert_skew` unique/top-k table; XT13 forced-spill probes |
| Ring-keep | Last 2 spilled layers stay resident from prefill's own ring stream | Misses −48% on 79K run, identical text |
| Base pins (67) | Top-34 L15 + top-33 L19 by measured decode touches | 64–72% touch coverage; 34/34 touched every request; misses −22% |
| Extension pins (+38) | Next ranks by greedy-merge aggregate, request-end registration | Coverage 66.4% → 81.9%; all touched every request |

## Per-workload sensitivity (measured 2026-12-14)

`expert_skew` run per workload (novel/reason/doc/multilingual/qwen-patch.json/
qwen-toolcall.json + long128k.txt control, 127,976 tok in) with a throwaway CSV-dump
patch (`AMD_ENGINE_SKEW_CSV`; raw data in `~/xt-probes/pin-sensitivity-20261214-115249/`
on the engine box — per-workload CSVs + stdout tables; control re-run at ctx=131072
after an OutOfBudget panic at ctx=262144). Counts are **decode/generation-phase
only** (300 greedy tokens/job; prompts are never sampled — `decode/experts.rs:60`),
the same phase as the TABLE derivation ("by decode touch frequency"). Protocol deltas
vs the derivation window: no speculative decoding, no n-gram/PLE table, raw file text
(no chat template).

**(a) The sparsest-first order does not generalize.** L40 (MTP) is always sparsest;
L19 is robustly rank 2–3 in 6 of 7 workloads; but the spill-4 set {15,19,20,24} is
never a stable top-4: L15's rank ranges 4 (doc) → 33 (qwen-toolcall), L20 3 → 30,
L24 2 → 10. qwen-toolcall.json is the strong outlier (L15 unique = 192/256). The
premise order "19,24,20,15,27" holds for L19 only.

**(b) Pin-table stability: low across diverse content.** Per-workload top-34/33 set
overlap vs TABLE: L15 2.9–11.8 %, L19 0–21.2 %. Touch-weighted coverage of the TABLE
experts: **1.7–17.2 % only** (L15 5.5–9.3 %, L19 1.7–17.2 %) vs 56.0–90.6 % for each
workload's own top-K oracle; EXT ranks add ≤10 points. Only 9–26 of the 34 TABLE-L15
experts are touched at all per workload (novel.txt: 9/34) — the derivation claim
"every hot expert is touched by every request" does not hold outside its corpus.
Coverage sits *below* the 13.3 % uniform-random expectation, i.e. the derivation
corpus's hot experts are actively cold for diverse content.

**Implication — where we landed.** The "64–72 % touch coverage" above is
corpus-internal (the 3-prompt derivation window); the measured serving gains (XT67
misses −8.6 % cold / −83 % warm, decode +3–4.8 %) apply to bench-family traffic like
that corpus. For diverse production content a static table captures single-digit
percent of touches — which is why **content-adaptive residency is the adopted
direction**: XT78's dynamic pin (`MOE_DYNAMIC_PIN=1`, live since 2026-12-14) keeps
the TABLE as a cold-start prior under online per-layer touch histograms, targeting
the oracle's 56–91 %. The XT64 harvest/seed line (unmerged branches) explored the
same direction from prefill routing; its freq seeding measured −1.5 % misses and was
not adopted.