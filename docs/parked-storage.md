# Parked-session storage — where we landed

What `main` runs today for parked conversations: the host-side shelf, its budgets and
eviction, plus the record of ideas tried and rejected and of candidates not built. The
original design plan (2026-12-14) went through XT80–XT85; raw measurement records live on
the `dev-records` branch.

## What parking is

When a conversation goes idle, its KV cache leaves the card: the payload is copied into a
host-side **shelf** (paged pages + checkpoints), and the session can later resume from any
of its checkpoints. On a 62 GiB box with a 38.1 GiB locked n-gram table, host RAM is the
binding resource — the shelf has to be budgeted, deduplicated and evicted conservatively.

## The problem (measured 2026-12-14)

Peak MemAvailable ran ~1–2 GiB with swap in use and PSI stalling — the shape that
OOM-crashed the box on 2026-12-14 when a concurrent standalone engine spawn stacked on
top. Three root causes:

1. **Full-context host blocks.** Every block set (live, spare) is allocated at ctx size —
   262,144 positions × 544 B × 2 (K+V) × 11 caches ≈ 2.92 GiB — regardless of actual
   sequence length; a 70K-token session holds ~73 % untouched address space.
2. **Handed exclusivity.** Only one handed parked entry could exist; parking a second long
   session evicted the first (losing KV *and* checkpoints → next resume is a full
   re-prefill). With several long agent sessions alternating this fired constantly (35
   handed transitions in 20 min of live traffic).
3. **Checkpoint mass.** Up to 48 slots × 63 MiB ≈ 3 GiB charged per parked entry; ~6
   sessions filled the 10 GiB budget on checkpoints alone, driving thinning churn (widened
   replay gaps) even when the KV itself was small.

## What is in main today

### Paged shelf with prefix dedup (`decode/ckpt/pages.rs`)

- A park's payload lands as fixed **1024-cell pages** (`PAGE_CELLS`, one mirror grain;
  ≈12 MiB per page-set across the 11 caches at ~12.7 KB/position with Q8_0 cells) from a
  shared pool — the *only* storage format. The earlier whole-buffer variants (packed,
  right-sized, exclusive handed restore machinery) were deleted in the collapse to
  paged-only (~440 net lines).
- The store is **keyed by `(page start, token hash)`**: identical token ranges at identical
  offsets produce identical cells (K/V projection, norms and RoPE are per-token row-wise
  ops), so each unique page-set is stored once and referenced by refcount from every entry
  whose tokens produce it. A hash hit is byte-verified against the source before the copy
  is skipped — correctness never depends on the hash.
- Payoff: same-session re-parks copy only the new tail pages; cross-session shared prefixes
  (system prompt, tool definitions) are stored once. `Parked` carries `shared_pages`; the
  shelf commit log reports hits/total.
- **Accounting:** physical bytes are charged at allocation, so the cap sees unique bytes
  only; an incoming park is charged its *marginal* bytes (pages not already in the store);
  free entries (`refs == 0`) retain their buffers for reuse and are reclaimed LRU-age-first
  under pressure.

### Handed classification + copy-fallback (XT82; `MOE_PARK_HAND_MIN=131072` live)

- A session longer than `max(kv_hot, hand_min)` classifies as **handed**: after the paged
  copy, the decoder gives up its full-context host planes — they rotate to the spare set (or
  a fresh charged set when no spare exists) — returning ~2.9 GiB of GTT per long parked
  session. Shorter sessions park as plain copies and keep their planes.
- When another handed entry is already shelved, the incoming session **force-copies**
  instead (`force_copy_park`): both survive, nothing is evicted — this removes the old
  evict-every-switch pathology for ≥2 long sessions.
- The handed classification stays on the entry for shelf-exclusivity accounting at resume.

### Checkpoints and budgets

- Checkpoints ride with the entry; `--park-ckpt-keep N` retains the newest N per parked
  conversation (XT81; default = `CKPT_SLOTS` = 48 = no effective cap; serving does not set
  it). Protected points are exempt from thinning.
- `--host-cache-budget` (serving: 12 GiB) is one ceiling over all host KV and checkpoint
  buffers — resident planes, spares, checkpoint pool, parked copies. `cache_room` reclaims
  spares/pool/free pages before refusing.
- `--park-budget` (serving: 10 GiB) caps the accounted shelf; `--park` entry count defaults
  to 8 and is not raised in serving (the byte budget binds, not the count).

### Eviction and refusal handling (XT85; `MOE_PARK_VICTIM_RETRY=1` live)

- Eviction is **age-based** — upstream's retention ordering `(tokens << 16) / (now − used
  + 1)`, a size-discounted LRU — conservative by design.
- On a host-cache refusal of the live sequence's park, the engine frees cold shelf data —
  thin unprotected checkpoints first, then whole entries oldest-first (`keep` exempt) —
  recomputes the park plan and retries once. Victim accounting credits only pages whose
  eviction drops refs to 0 (shared pages counted once, at the last referrer), and the retry
  shortfall reserves the end-checkpoint slot.
- Resume materializes pages back into the decoder's linear planes; a prefix-only resume
  leaves the entry intact for later resumption — shared prefixes survive across sessions.

### Observability (XT80; live)

Per-request shelf bytes, parked planes, spares and host total/peak in the round-log first
lines + stderr shelf lines; `shared_pages` hit counters on the commit log.

## Tried and rejected (record)

- **Per-block KV usage counters (XT82 Step 1 / XT83)** — built (`attn_usage` kernel,
  `MOE_KV_USAGE=1`, per-park snapshots, usage-ranked victim hooks), then fully reverted
  (`8e35cf0`): trimming/replay v1 hit the fidelity boundary — the engine cannot know which
  parked context a future request will reuse, so usage-ranked eviction risks silent context
  loss. Eviction stays age-based and conservative (the MA5 residual). The paged shelf + LRU
  from the same branch were kept.
- **Usage-based trimming without paging** — saves zero bytes against whole-plane allocations
  and risks silent context loss on topic shifts.
- **Checkpoint-retained demotion** (evict KV, keep checkpoints) — proven useless: resume
  from a checkpoint requires its KV prefix; without it, replay either double-applies GDN
  state or attends to holes.
- **Raising budgets to make pressure disappear** — RAM is finite (62 GiB, 38 GiB locked
  floor); every GiB of shelf growth is a GiB less headroom for concurrent windows/builds —
  the 2026-12-14 OOM was exactly that shape.
- **Right-sized handed sets / kernel-addressed paging of active planes** (old Phase 2 /
  Step 2b) — not built: live decoder planes stay full-context by design (kernel addressing
  is linear), and paged copies + plane release removed the binding waste without kernel
  work. Stays a candidate only if measurements ever show the resident planes binding.
- **Raising `--park` count** (8 → 24) — considered, not adopted.

## Candidates (recorded ideas, not built)

- **Per-park expert-residency snapshot** (user idea, 2026-12-16): store the MoE expert IDs
  resident at park time (hot-first; ≤2 KB sidecar per entry), restore through the
  post-prefill preload hook at resume — session-scoped working-set restoration on top of the
  global pins. Value bound: full working set ~718 slots ≈ 1.1 GiB of expert bytes; wins for
  long-decode resumes, loses for tiny turns; a top-N-per-layer cut bounds the DMA cost.
- **Resident-prefix skip on switch** (old Phase 4 Slice 2): when outgoing and incoming
  sessions share a token prefix, skip copying the shared range device-side (range-based on
  tier residency state); only divergent pages move in both directions. Design exists; not
  implemented.
- **Checkpoint store for branchability** (Slice 3): a refcounted checkpoint store keyed by
  `(position, prefix hash)` so any surviving entry can branch from a shared (pages +
  checkpoint) pair even after the original is evicted — build only if mid-sequence branching
  becomes a product requirement.

## Principles that shaped this

- **No silent correctness trades** — residency changes never change outputs; greedy-identity
  gates throughout.
- **Accounting honesty** — every GTT byte belongs to exactly one budget domain, visible in
  per-request reports.
- **Copy costs are paid at transitions; RAM is held for durations.**
- **Gate behind knobs, adopt on measurements** — each phase shipped default-off and was
  adopted only when its gates passed.