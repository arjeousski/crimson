//! Card-fit dynamic solver — prototype (P2.0a).
//!
//! Pure startup parameter computation: [`solve`] maps resolved inputs (card class, effective
//! VRAM, keep, host RAM, model bytes, user intent) to the load-time parameter set, walking the
//! shrink ladder from `todo/2026-12-17-card-profile-design.md` (dev-records). No probing happens
//! here — the caller fills [`SolveInputs`] from `gpu::devices()` / `vram_cap()` /
//! `limits::available()` and applies the CLI > env > solver > const chain around it, so every
//! decision is unit-testable.
//!
//! Fit model mirrors `engine_worker` + `load_experts`: the partition reserve (kv per seat +
//! prefill scratch + fixed + keep + effective pool target) is kept free above weight
//! placement, and whole expert layers beyond it spill to host — so spill count is a
//! *prediction* of placement, not a walked lever. Quality tiers (EXT_C window, pin bands)
//! free no bytes — they are derived flags from the final pool size, in the measured loss
//! order EXT_C → pins → pool → ring → chunk → spill.

use crate::attn::{AttnCache, seq_slots};
use crate::decode::seq_room;

/// Card class for heuristic preferences (name-gated like `server_chunk`, `decode/prefill/chunk.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardKind {
    /// RX 7900 XTX — today's path; the solver must reproduce current resolution here.
    Xtx,
    /// RX 7900 XT — the dev card; tuned set is computed.
    Xt,
    Other,
}

impl CardKind {
    /// Suffix classification mirroring `server_chunk`'s name gate (`decode/prefill/chunk.rs`).
    pub fn classify(name: &str) -> CardKind {
        let model = name.split_once(" (").map_or(name, |(model, _)| model);
        if model.ends_with("RX 7900 XTX") {
            CardKind::Xtx
        } else if model.ends_with("RX 7900 XT") {
            CardKind::Xt
        } else {
            CardKind::Other
        }
    }
}

/// Resolved inputs; every field is a startup-resolved value, never a probe.
#[derive(Clone, Copy, Debug)]
pub struct SolveInputs {
    pub card: CardKind,
    /// Card VRAM total (MiB), `DeviceInfo.vram >> 20`.
    pub vram_total_mib: u64,
    /// Resolved cap (`--vram-cap-mib` / `AMD_ENGINE_VRAM_CAP_MIB`), if any.
    pub cap_mib: Option<u64>,
    /// Resolved device keep (MiB) — a user-set value wins; the solver never shrinks it.
    pub keep_mib: u64,
    /// `MemAvailable` at probe time (MiB) — tables the user chose to lock are already excluded.
    /// Generic sizing, no ngram special-casing (decision 4, 2026-12-17).
    pub host_ram_mib: u64,
    /// Device-placeable weight bytes (MiB) — see [`device_weight_mib`]; exact tensor bytes
    /// from GGUF metadata, not a file-size proxy.
    pub weights_total_mib: u64,
    /// One expert layer's device bytes (MiB) — spill granularity.
    pub expert_layer_mib: u64,
    /// Prefill plan device bytes (MiB) at chunk 1024 / 2048. Caller: `Decoder::prefill_plan`.
    pub pf_1024_mib: u64,
    pub pf_2048_mib: u64,
    /// Resolved prefill chunk (`pf_max()` at solve time) and its plan bytes at `ctx` — the
    /// `pf_head` reserve pool sizing subtracts (build.rs: scratch + PLE rows + margin + shortlist).
    pub pf_max_tok: u32,
    pub pf_max_plan_mib: u64,
    /// F16 prefill format gate (mirrors `server_chunk`'s F16 condition).
    pub pf_f16: bool,
    pub ctx: u32,
    pub seqs: usize,
    pub q8: bool,
    /// Resolved `MOE_TARGET_MIB` knob (MiB) — CLI > env > const 900. The solver floors it by
    /// slot planes + extra exactly as `budget.rs` does; the effective target is an output.
    pub moe_target_mib: u64,
}

/// The computed load-time parameter set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolvedConfig {
    /// 1024 or 2048.
    pub chunk: u32,
    /// Per-seat context after the seat split.
    pub ctx_out: u32,
    /// Per-seat hot residency; `== ctx_out` is the single-buffer variant (slots = 0).
    pub hot: u32,
    /// Expert layers forced to host (device keeps the rest — layers are never dropped).
    pub spill_layers: u32,
    /// Effective pool target (MiB): the resolved knob floored by slot planes + extra,
    /// mirroring `budget.rs`.
    pub moe_target_mib: u64,
    /// MoE pool slot capacity — mirrors `MoeCache::new`'s `n_slots_max`: min(avail / slot bytes,
    /// spill_layers × 256), where avail is the leftover at pool sizing: the card minus device
    /// weights, KV hot ring and wscratch arena, minus pf_head and keep. The engine subtracts KV
    /// planes from the usable region when the ring is active; P2.0b refines with real plane bytes.
    pub moe_slots: u32,
    /// Pre-fill ring depth (0/1/2), derived from the capped pool vs one expert layer, mirroring
    /// `prefill_ring_info`. 0 = no ring: either no spilled layers (no pool at all) or a pool
    /// below one layer — the latter disables async streaming and prefill falls back to host
    /// reads (measured 3× TTFT, win-20261217-113440). Depth 2 needs ≥ 2× layer bytes: measured
    /// ~7 % prefill-rate win over depth 1 (same window).
    pub prefill_ring: usize,
    pub park_budget_bytes: u64,
    pub host_cache_budget_bytes: u64,
    /// Quality-tier flags — derived from the final pool size, never a fit lever.
    pub ext_c: bool,
    pub pins: bool,
    /// False when predicted spill exceeds the ceiling even after every degradation lever.
    pub feasible: bool,
}

/// Non-MoE fixed partition (MiB) — derived from `budget::FIXED_BYTES`.
const FIXED_MIB: u64 = crate::budget::FIXED_BYTES >> 20;
/// Pool-floor extra (MiB) — mirrors `budget.rs`'s slot-planes + 840 MiB floor.
const POOL_FLOOR_EXTRA_MIB: u64 = 840;
/// Pool slots per expert layer — derived from `moe::N_EXPERT` (one slot per expert).
const SLOTS_PER_LAYER: u64 = crate::moe::N_EXPERT;
/// Pin band lower edge (MoE pool slots): the measured [512, 617) band lives in pool slot indices
/// (XT67/77b/78; XT76 showed the straddle against `n_slots_deep`), not KV ring slots. Threshold
/// is a placeholder until P2.3.
const PIN_BAND_MIN_SLOTS: u32 = 512;
/// Hot-ring search step (tokens); ring granularity is 1,024, coarser steps keep v1 walk short.
const HOT_STEP: u32 = 8192;
/// Hot-ring floor (tokens) — derived from `attn::HOT_MIN`.
const HOT_FLOOR: u32 = crate::attn::HOT_MIN;
/// Measured hot-residency anchor for XT (dev card): live serving pins `--kv-hot 65536` at
/// ctx 262144 (win-20261217-113440 geometry); env-less launches should reproduce it.
const HOT_ANCHOR: u32 = 65_536;
/// Spill ceiling: every expert layer may move to host, but a layer is never dropped.
const MAX_SPILL_LAYERS: u32 = 40;

/// Ladder order as data (Axis-1 quality tiers then Axis-2 byte levers), asserted in tests so a
/// reordering is a visible diff, not a silent behaviour change.
pub const LADDER: [&str; 6] = [
    "ext_c",        // tier 1: window C needs a live pool
    "pins",         // tier 2: request-end pin bands
    "moe_target",   // tier 3: pool capacity to floor
    "hot",          // tier 4: ring residency (byte lever)
    "chunk",        // tier 5: 2048 -> 1024 (byte lever)
    "spill_layers", // tier 6: layers to host — a placement output, not walked (never dropped)
];

/// KV bytes (MiB) for one (ctx, hot) split at `seqs` seats — mirrors `budget.rs::compute`.
fn kv_mib(ctx_out: u32, q8: bool, hot: u32, seqs: usize) -> u64 {
    let slots = if hot < ctx_out {
        seq_slots(ctx_out, hot, seqs)
    } else {
        0
    };
    let head = AttnCache::slot_head_bytes(ctx_out, slots);
    ((AttnCache::bytes_hot(ctx_out, q8, hot) * 11 + head) * seqs.max(1) as u64) >> 20
}

/// Device KV bytes actually allocated before pool sizing (MiB) — mirrors `with_seqs`: one hot
/// ring per attention-layer cache (10 trunk + the MTP draft = 11, the same ×11 `budget.rs` uses),
/// plus a per-cache slot buffer when experts are spilled (`has_host_moe` ⟺ spill > 0; without
/// spill there is no pool to size). Distinct from [`kv_mib`], which mirrors the reserve term.
fn kv_device_mib(ctx: u32, q8: bool, hot: u32, seqs: usize, spill: u32) -> u64 {
    let rings = AttnCache::bytes_hot(ctx, q8, hot) * 11;
    let heads = if spill > 0 {
        AttnCache::slot_head_bytes(ctx, seq_slots(ctx, hot, seqs)) * 11
    } else {
        0
    };
    (rings + heads) >> 20
}
/// Pool floor (MiB): slot planes × seats + extra — mirrors `budget.rs`.
fn pool_floor_mib(q8: bool, hot: u32, ctx_out: u32, seqs: usize) -> u64 {
    let slots = if hot < ctx_out {
        seq_slots(ctx_out, hot, seqs)
    } else {
        0
    };
    let planes = AttnCache::slot_planes_bytes(q8, slots).next_multiple_of(256) * 11;
    ((planes * seqs.max(1) as u64) >> 20) + POOL_FLOOR_EXTRA_MIB
}

/// Partition reserve + effective pool target (MiB) for one config — mirrors `Budgets::total()`
/// and its `max(knob, slot-planes×seqs + extra)` floor.
fn partition_mib(i: &SolveInputs, chunk: u32, hot: u32, ctx_out: u32, knob_mib: u64) -> (u64, u64) {
    let pf = if chunk == 2048 {
        i.pf_2048_mib
    } else {
        i.pf_1024_mib
    };
    let floor = pool_floor_mib(i.q8, hot, ctx_out, i.seqs);
    let target = knob_mib.max(floor);
    (
        kv_mib(ctx_out, i.q8, hot, i.seqs) + pf + FIXED_MIB + i.keep_mib + target,
        target,
    )
}

/// Expert layers that weight placement spills to host — mirrors `load_experts`: the loader
/// fills device space above the partition reserve with weights; whole expert layers beyond it
/// go to host. Raw ceil (unclamped) so callers can detect infeasibility.
fn spill_needed(i: &SolveInputs, chunk: u32, hot: u32, ctx_out: u32, knob_mib: u64) -> u64 {
    let (reserve, _) = partition_mib(i, chunk, hot, ctx_out, knob_mib);
    let over = i
        .weights_total_mib
        .saturating_sub(eff_of(i).saturating_sub(reserve));
    if over == 0 {
        return 0;
    }
    if i.expert_layer_mib == 0 {
        return u64::MAX; // overflow with no spillable granularity — infeasible.
    }
    over.div_ceil(i.expert_layer_mib)
}
fn eff_of(i: &SolveInputs) -> u64 {
    i.vram_total_mib.min(i.cap_mib.unwrap_or(u64::MAX))
}

/// Device-placeable weight bytes (MiB) from GGUF metadata — mirrors `plan_with_budget`'s
/// tensor set: shard-0 tensors minus [`HOST_ONLY`], and minus BAR-placed tensors when the
/// BAR heap is separate from the device heap (split-aperture boxes; on merged heaps BAR
/// bytes draw on the same budget). Rounding up keeps the spill prediction conservative.
pub fn device_weight_mib(tensors: &[gguf::TensorInfo], bar_separate: bool) -> u64 {
    let mut bytes = 0u64;
    for t in tensors {
        if t.shard != 0 || crate::weights::HOST_ONLY.contains(&t.name.as_str()) {
            continue;
        }
        if bar_separate && crate::weights::BAR.contains(&t.name.as_str()) {
            continue;
        }
        bytes += t.n_bytes();
    }
    bytes.div_ceil(1 << 20)
}

/// One expert layer's device bytes (MiB) — the granularity `plan_with_budget` overflows to
/// host. Routed-expert tensors of trunk block 0; blocks are shape-identical, and MTP
/// (blk.40) stays resident first so it never sets the granularity.
pub fn expert_layer_mib(tensors: &[gguf::TensorInfo]) -> u64 {
    let mut bytes = 0u64;
    for t in tensors {
        if t.shard == 0
            && crate::weights::is_routed_exps(&t.name)
            && crate::weights::block_index(&t.name) == Some(0)
        {
            bytes += t.n_bytes();
        }
    }
    bytes.div_ceil(1 << 20)
}

/// Single-pass solve: chunk preference → residency (XT anchors to the measured serving point;
/// other cards keep today's V1-then-formula choice) → placement prediction → degradation levers
/// (target → floor, hot ↓, chunk ↓) when placement exceeds the spill ceiling → quality tiers
/// derived from the final pool size → host budgets from `MemAvailable`.
pub fn solve(i: &SolveInputs) -> SolvedConfig {
    let (ctx_out, hot_auto) = seq_room(i.ctx, i.q8, i.seqs.max(1));

    // Chunk preference: XTX/XT + F16 → 2048; every other card 1024 (`server_chunk`'s gate).
    let mut chunk = if i.card != CardKind::Other && i.pf_f16 {
        2048
    } else {
        1024
    };

    // Residency: XT anchors to the measured serving point — hot = min(65536, ctx_out), which
    // is the single-buffer variant whenever ctx_out ≤ 65536. Cards without a measured anchor
    // keep today's choice: V1 when weights fit beside the partition with no spill at all,
    // else V2 at the formula reference (`hot_auto`).
    let mut hot = if i.card == CardKind::Xt {
        HOT_ANCHOR.min(ctx_out)
    } else {
        ctx_out
    };
    let mut knob = i.moe_target_mib;
    let mut need = spill_needed(i, chunk, hot, ctx_out, knob);
    if i.card != CardKind::Xt && need > 0 {
        hot = hot_auto.min(ctx_out);
        need = spill_needed(i, chunk, hot, ctx_out, knob);
    }

    // Degradation levers when placement exceeds the ceiling (LADDER tiers 3-5; spill itself
    // follows placement). The target can only drop to its floor — the pool never goes below it.
    while need > MAX_SPILL_LAYERS as u64 {
        if knob > 0 && partition_mib(i, chunk, hot, ctx_out, 0).1 < knob {
            knob = 0;
            need = spill_needed(i, chunk, hot, ctx_out, knob);
            continue;
        }
        if hot > HOT_FLOOR {
            hot = hot.saturating_sub(HOT_STEP).max(HOT_FLOOR);
            need = spill_needed(i, chunk, hot, ctx_out, knob);
            continue;
        }
        if chunk == 2048 {
            chunk = 1024;
            need = spill_needed(i, chunk, hot, ctx_out, knob);
            continue;
        }
        break; // every lever spent — report infeasibility honestly.
    }

    let feasible = need <= MAX_SPILL_LAYERS as u64;
    let spill = need.min(MAX_SPILL_LAYERS as u64) as u32;
    let (_, target) = partition_mib(i, chunk, hot, ctx_out, knob);

    // Quality tiers + pool geometry from the final placement (Axis 1 — they free no bytes).
    // Slot prediction mirrors MoeCache::new's n_slots_max = min(avail/slot_bytes, spill×256,
    // 65534): avail is the leftover at pool sizing — the card minus everything allocated before
    // it (device weights, KV hot ring, wscratch arena) minus pf_head and keep. Slot bytes derive
    // from expert-layer bytes (one layer = 256 slots, ring-keep layout).
    let slot_kib = i.expert_layer_mib.saturating_mul(1024) / SLOTS_PER_LAYER;
    let weights_dev = i
        .weights_total_mib
        .saturating_sub(spill as u64 * i.expert_layer_mib);
    let kv = kv_device_mib(i.ctx, i.q8, hot, i.seqs, spill);
    let wscratch = crate::decode::scratch::wscratch_bytes(i.ctx) >> 20;
    let gdn_states = crate::decode::scratch::gdn_state_bytes() >> 20;
    // build.rs pf_head: scratch plan + PLE rows (pf_max·2048·4 B) + 1 MiB margin + 88 MiB
    // shortlist/tower. The unify-arena aliasing branch stays parked (gate off).
    let pf_head = i.pf_max_plan_mib + ((u64::from(i.pf_max_tok) * 2048 * 4) >> 20) + 1 + 88;
    let avail =
        eff_of(i).saturating_sub(weights_dev + kv + wscratch + gdn_states + pf_head + i.keep_mib);
    let moe_slots = if spill == 0 || slot_kib == 0 {
        0
    } else {
        (avail.saturating_mul(1024) / slot_kib)
            .min(spill as u64 * SLOTS_PER_LAYER)
            .min(65_534) as u32
    };
    // The pin band lives in MoE pool slot indices (XT76: measured [512, 617)), not KV ring slots.
    let pins = moe_slots >= PIN_BAND_MIN_SLOTS;
    // EXT_C applies whenever a live pool exists (default-on knob); the old residual-based
    // derivation belonged to the retired fit model.
    let ext_c = moe_slots > 0;
    // Ring depth mirrors prefill_ring_info's capacity ladder against the CAPPED pool (spill×256
    // slots); depth 0 with a live pool disables async streaming → host-read fallback.
    let eff_pool_mib = (moe_slots as u64 * slot_kib) >> 10;
    let prefill_ring: usize = if spill == 0 || eff_pool_mib < i.expert_layer_mib {
        0
    } else if eff_pool_mib >= 2 * i.expert_layer_mib {
        2
    } else {
        1
    };
    // Host budgets: generic `MemAvailable` sizing (decision 4 — no ngram special-casing).
    // Placeholder ratios; they reproduce the serving pins (10 / 12 GiB) on a 62 GiB box.
    let park_mib = (i.host_ram_mib / 6).clamp(2_048, 10_240);
    let cache_mib = (i.host_ram_mib / 5).clamp(4_096, 12_288);

    SolvedConfig {
        chunk,
        ctx_out,
        hot,
        spill_layers: spill,
        moe_target_mib: target,
        moe_slots,
        prefill_ring,
        park_budget_bytes: park_mib << 20,
        host_cache_budget_bytes: cache_mib << 20,
        ext_c,
        pins,
        feasible,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Model constants are measured values: device-placeable weights 19,222 MiB (shard-0 minus BAR),
    /// expert layer = 416 MiB from the ring startup log; pf plans are exact (prefill_plan) at
    /// ctx 262144. Exact tensor bytes come from GGUF metadata via cardfit_probe.
    fn inputs(card: CardKind, vram_total_mib: u64, cap: Option<u64>) -> SolveInputs {
        SolveInputs {
            card,
            vram_total_mib,
            cap_mib: cap,
            keep_mib: 64,
            host_ram_mib: 62 * 1024,
            weights_total_mib: 19_222,
            expert_layer_mib: 416,
            pf_1024_mib: 232,
            pf_2048_mib: 419,
            pf_max_tok: 2048,
            pf_max_plan_mib: 419,
            pf_f16: true,
            ctx: 65_536,
            seqs: 1,
            q8: true,
            moe_target_mib: 900,
        }
    }

    #[test]
    fn classify_suffixes() {
        assert_eq!(
            CardKind::classify("AMD Radeon RX 7900 XTX (RADV NAVI32)"),
            CardKind::Xtx
        );
        assert_eq!(
            CardKind::classify("AMD Radeon RX 7900 XT (RADV NAVI31)"),
            CardKind::Xt
        );
        assert_eq!(CardKind::classify("Radeon AI PRO R9700"), CardKind::Other);
    }

    #[test]
    fn ladder_order_is_data() {
        assert_eq!(
            LADDER,
            [
                "ext_c",
                "pins",
                "moe_target",
                "hot",
                "chunk",
                "spill_layers"
            ]
        );
    }

    #[test]
    fn single_buffer_variant_when_it_fits() {
        // Generous card: V1 (hot == ctx_out, slots = 0) must be chosen over any ring split.
        let i = inputs(CardKind::Xt, 65_536, None);
        let s = solve(&i);
        assert!(s.feasible);
        assert_eq!(s.hot, s.ctx_out);
        assert_eq!(s.chunk, 2048);
    }

    #[test]
    fn deep_ctx_ring_split_under_cap() {
        // 16 GiB cap on a 20 GiB card at deep ctx: the walk must adapt (spill and/or shrink hot)
        // and stay feasible — layers are never dropped.
        let mut i = inputs(CardKind::Xt, 20_480, Some(16_384));
        i.ctx = 262_144;
        let s = solve(&i);
        assert!(
            s.feasible,
            "capped deep-ctx config must stay feasible via the ladder"
        );
        assert!(s.hot < s.ctx_out || s.spill_layers > 0);
        assert!(s.spill_layers <= MAX_SPILL_LAYERS);
    }

    #[test]
    fn cap_changes_config_and_stays_feasible() {
        // Capping VRAM must change the computed set and stay feasible via the ladder.
        let a = solve(&inputs(CardKind::Xt, 20_480, None));
        let b = solve(&inputs(CardKind::Xt, 20_480, Some(16_384)));
        assert!(a.feasible && b.feasible);
        assert_ne!(a, b);
        assert!(b.spill_layers <= MAX_SPILL_LAYERS);
    }

    #[test]
    fn keep_never_grows_the_placement() {
        // A larger resolved keep (e.g. 256) draws on the same device bytes as weights, so it
        // can only push predicted spill up — never down.
        let mut i = inputs(CardKind::Xt, 20_480, None);
        i.ctx = 262_144;
        let a = solve(&i);
        let mut hi = i;
        hi.keep_mib = 256;
        let b = solve(&hi);
        assert!(a.feasible && b.feasible);
        assert!(b.spill_layers >= a.spill_layers);
    }
    #[test]
    fn chunk_prefers_2048_on_xt_f16_only() {
        let xt = solve(&inputs(CardKind::Xt, 65_536, None));
        assert_eq!(xt.chunk, 2048);
        let other = solve(&inputs(CardKind::Other, 65_536, None));
        assert_eq!(other.chunk, 1024);
    }

    #[test]
    fn tiers_consistent_with_pool_size() {
        // The flags must agree with the recomputed pool geometry (wiring check).
        let mut i = inputs(CardKind::Xt, 20_480, None);
        i.ctx = 262_144;
        let s = solve(&i);
        let slot_kib = i.expert_layer_mib * 1024 / SLOTS_PER_LAYER;
        let weights_dev = i.weights_total_mib - s.spill_layers as u64 * i.expert_layer_mib;
        let kv = kv_device_mib(i.ctx, i.q8, s.hot, i.seqs, s.spill_layers);
        let wscratch = crate::decode::scratch::wscratch_bytes(i.ctx) >> 20;
        let gdn_states = crate::decode::scratch::gdn_state_bytes() >> 20;
        let pf_head = i.pf_max_plan_mib + ((u64::from(i.pf_max_tok) * 2048 * 4) >> 20) + 1 + 88;
        let avail = eff_of(&i)
            .saturating_sub(weights_dev + kv + wscratch + gdn_states + pf_head + i.keep_mib);
        let expect_slots =
            ((avail * 1024 / slot_kib).min(s.spill_layers as u64 * SLOTS_PER_LAYER)) as u32;
        assert_eq!(s.moe_slots, expect_slots);
        assert!(!s.pins || s.moe_slots >= PIN_BAND_MIN_SLOTS);
        assert_eq!(s.ext_c, s.moe_slots > 0);
        let eff_pool = (s.moe_slots as u64 * slot_kib) >> 10;
        let expect_ring = if s.spill_layers == 0 || eff_pool < i.expert_layer_mib {
            0
        } else if eff_pool >= 2 * i.expert_layer_mib {
            2
        } else {
            1
        };
        assert_eq!(s.prefill_ring, expect_ring);
    }

    #[test]
    fn print_pool_terms() {
        // Calibration aid (run with --nocapture): the avail-mirror term breakdown at the anchor
        // geometry, to compare against MoeCache's actual pool sizing on a real load.
        let mut i = inputs(CardKind::Xt, 20_480, None);
        i.ctx = 262_144;
        let s = solve(&i);
        let weights_dev = i.weights_total_mib - s.spill_layers as u64 * i.expert_layer_mib;
        let kv = kv_device_mib(i.ctx, i.q8, s.hot, i.seqs, s.spill_layers);
        let wscratch = crate::decode::scratch::wscratch_bytes(i.ctx) >> 20;
        let gdn = crate::decode::scratch::gdn_state_bytes() >> 20;
        let pf_head = i.pf_max_plan_mib + ((u64::from(i.pf_max_tok) * 2048 * 4) >> 20) + 1 + 88;
        eprintln!(
            "terms: eff={} weights_dev={weights_dev} kv={kv} wscratch={wscratch} gdn={gdn} pf_head={pf_head} keep={} -> avail={}",
            eff_of(&i),
            i.keep_mib,
            eff_of(&i) - weights_dev - kv - wscratch - gdn - pf_head - i.keep_mib
        );
        eprintln!(
            "solved: slots={} spill={} hot={} (live actual: ~580 slots @ avail ~942 MiB)",
            s.moe_slots, s.spill_layers, s.hot
        );
    }

    #[test]
    fn spill_prediction_is_ceil_of_overflow() {
        // Placement prediction must be the exact ceil of the byte overflow, like load_experts.
        let mut i = inputs(CardKind::Xtx, 24_576, None);
        let (ctx_out, _) = seq_room(i.ctx, i.q8, 1);
        let (reserve, _) = partition_mib(&i, 2048, ctx_out, ctx_out, i.moe_target_mib);
        let space = i.vram_total_mib - reserve;
        i.weights_total_mib = space + i.expert_layer_mib;
        assert_eq!(
            spill_needed(&i, 2048, ctx_out, ctx_out, i.moe_target_mib),
            1
        );
        i.weights_total_mib = space + 2 * i.expert_layer_mib + 1;
        assert_eq!(
            spill_needed(&i, 2048, ctx_out, ctx_out, i.moe_target_mib),
            3
        );
        i.weights_total_mib = space;
        assert_eq!(
            spill_needed(&i, 2048, ctx_out, ctx_out, i.moe_target_mib),
            0
        );
    }

    fn ti(name: &str, rows: u64, cols: u64, shard: usize) -> gguf::TensorInfo {
        gguf::TensorInfo {
            name: name.to_string(),
            dims: vec![cols, rows],
            ty: gguf::GgmlType::F32,
            offset: 0,
            shard,
        }
    }

    #[test]
    fn device_weight_mib_mirrors_plan_tensor_set() {
        // plan_with_budget's set: shard-0 minus HOST_ONLY, minus BAR when the heaps split.
        let ts = [
            ti("blk.0.ffn_gate_exps.weight", 512, 2048, 0),
            ti("token_embd.weight", 1024, 2048, 0),
            ti("per_layer_token_embd.weight", 8, 2048, 0),
            ti("blk.0.attn_q.weight", 2048, 2048, 1),
        ];
        assert_eq!(device_weight_mib(&ts, true), 4);
        assert_eq!(device_weight_mib(&ts, false), 12);
    }

    #[test]
    fn expert_layer_mib_sums_block0_routed_only() {
        let ts = [
            ti("blk.0.ffn_gate_exps.weight", 512, 2048, 0),
            ti("blk.0.ffn_up_exps.weight", 512, 2048, 0),
            ti("blk.0.ffn_down_exps.weight", 512, 2048, 0),
            ti("blk.7.ffn_gate_exps.weight", 512, 2048, 0),
            ti("blk.40.ffn_gate_exps.weight", 512, 2048, 0),
            ti("blk.0.ffn_gate_inp.weight", 256, 2048, 0),
        ];
        assert_eq!(expert_layer_mib(&ts), 12);
    }

    #[test]
    fn anchor_row_reaches_measured_quality() {
        // XT default row must reproduce the measured serving geometry: anchor hot/chunk, spill
        // near the live 4 layers, pool in the pin band → ring depth 2 (win-20261217-113440).
        let mut i = inputs(CardKind::Xt, 20_480, None);
        i.ctx = 262_144;
        let s = solve(&i);
        assert!(s.feasible);
        assert_eq!(s.hot, HOT_ANCHOR);
        assert_eq!(s.chunk, 2048);
        assert_eq!(s.spill_layers, 4); // probe-verified exact (cardfit_probe, 2026-12-17)
        assert!(
            s.moe_slots >= PIN_BAND_MIN_SLOTS,
            "pool must reach the pin band"
        );
        assert!(s.pins);
        assert_eq!(s.prefill_ring, 2);
        let g = solve(&inputs(CardKind::Xtx, 24_576, None));
        assert_eq!(g.spill_layers, 0);
        assert_eq!(g.moe_slots, 0);
        assert_eq!(g.prefill_ring, 0);
    }

    #[test]
    fn host_budgets_reproduce_serving_at_62g() {
        let s = solve(&inputs(CardKind::Xt, 20_480, None));
        assert_eq!(s.park_budget_bytes, 10 << 30);
        assert_eq!(s.host_cache_budget_bytes, 12 << 30);
        let mut tiny = inputs(CardKind::Xt, 20_480, None);
        tiny.host_ram_mib = 8 * 1024;
        let t = solve(&tiny);
        assert_eq!(t.park_budget_bytes, 2 << 30);
        assert_eq!(t.host_cache_budget_bytes, 4 << 30);
    }
    /// Scenario-matrix printout (P2.0b verification aid): run with
    /// `cargo test -p engine --lib cardfit::tests::scenario_matrix_printout -- --nocapture`.
    /// Model constants are measured values (probe-verified exact bytes from GGUF metadata);
    /// exact tensor bytes arrive with the GGUF-metadata wiring.
    #[test]
    fn scenario_matrix_printout() {
        fn sc(
            card: CardKind,
            vram_total_mib: u64,
            cap: Option<u64>,
            keep_mib: u64,
            ctx: u32,
            seqs: usize,
        ) -> SolveInputs {
            let mut i = inputs(card, vram_total_mib, cap);
            i.keep_mib = keep_mib;
            i.ctx = ctx;
            i.seqs = seqs;
            i
        }
        let scenarios = [
            (
                "XTX 24G keep64 ctx131k s1",
                sc(CardKind::Xtx, 24_576, None, 64, 131_072, 1),
            ),
            (
                "XT 20G keep64 ctx262k s1",
                sc(CardKind::Xt, 20_480, None, 64, 262_144, 1),
            ),
            (
                "XT 20G cap16G keep64 ctx262k s1",
                sc(CardKind::Xt, 20_480, Some(16_384), 64, 262_144, 1),
            ),
            (
                "XT 20G keep256 ctx262k s1",
                sc(CardKind::Xt, 20_480, None, 256, 262_144, 1),
            ),
            (
                "XT cap16G keep256 ctx131k s2",
                sc(CardKind::Xt, 20_480, Some(16_384), 256, 131_072, 2),
            ),
            (
                "XT cap16G keep64 ctx131k s1",
                sc(CardKind::Xt, 20_480, Some(16_384), 64, 131_072, 1),
            ),
            (
                "R9700 32G keep64 ctx262k s1",
                sc(CardKind::Other, 32_768, None, 64, 262_144, 1),
            ),
            (
                "XT cap12G keep64 ctx262k s1",
                sc(CardKind::Xt, 20_480, Some(12_288), 64, 262_144, 1),
            ),
        ];
        println!(
            "{:<36} {:>5} {:>7} {:>7} {:<10} {:>5} {:>7} {:>6} {:>4} {:>5} {:>5} {:>8}",
            "scenario",
            "chunk",
            "ctx_out",
            "hot",
            "variant",
            "spill",
            "target",
            "slots",
            "ring",
            "pins",
            "ext_c",
            "feasible"
        );
        for (name, i) in scenarios {
            let s = solve(&i);
            let variant = if s.hot == s.ctx_out {
                "V1 single"
            } else {
                "V2 ring"
            };
            println!(
                "{name:<36} {:>5} {:>7} {:>7} {variant:<10} {:>5} {:>7} {:>6} {:>4} {:>5} {:>5} {:>8}",
                s.chunk,
                s.ctx_out,
                s.hot,
                s.spill_layers,
                s.moe_target_mib,
                s.moe_slots,
                s.prefill_ring,
                s.pins,
                s.ext_c,
                s.feasible
            );
        }
    }
}
