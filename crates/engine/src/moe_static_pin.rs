//! XT67 static-pin (`MOE_STATIC_PIN=1`): park a fixed top-K expert set per cold spill layer in
//! the base slots that survive prefill, forever. The prefill wipe is state-only (XT67): ring
//! copies only ever write slots `[0, n_ring*256)` (the ring-kept layers), so the cold base band
//! keeps its bytes across requests — but `reset_after_prefill` throws the registration away and
//! decode re-misses + re-DMA's the hottest experts on every request. This module places a static
//! popularity table once (bulk DMA mirroring XT31 `preload`'s job loop) and re-registers it after
//! every wipe — metadata-only when the slot survived, re-DMA only if decode evicted it; ~67
//! first-touch misses/request become hits.
//!
//! Table: top-34 of layer 15 + top-33 of layer 19 by decode touch frequency, derived offline from
//! the `MOE_PREFIX_SKEW` per-request histograms (window `xt67-prefix-20261213-010320`, 3 distinct
//! prompts; top-34 covers 65.9 % / 68.1 % of touches and every hot expert is touched by every
//! request — see `xt/XT67-cross-request-residency-retention.md`). No weight permutation needed:
//! `slot_of` maps arbitrary experts to arbitrary slots (that is what makes this simpler than
//! XT69's anchored-end scheme).
//!
//! XT77 extended table — ranks 35..55 of L15 and 34..50 of L19 (greedy-merge aggregate of the same
//! histograms; cold-touch coverage 66.4 % -> 81.9 %) — bump-allocates past the base band into
//! scratch extension slots `[ext_n_pool, n_slots_max)`: 38 extra cold experts resident through the
//! decode phase, dropped by the next prefill. The original per-chunk registration (`MOE_PIN_EXT=1`)
//! was measured as a regression (TTFT +2.2 % short / +395 ms @128k — a ~62 MiB re-DMA at every
//! chunk boundary — against a sub-floor decode gain) and REMOVED; `=1` now warns and does nothing
//! (see `xt/XT77-cold-band-extension.md`).
//!
//! XT77b (`MOE_PIN_EXT=2`): same table, same decode residency, registered ONCE at request end —
//! [`register_extras`] runs from the preload path (`Decoder::moe_preload`, called by `prompt_done`)
//! before the first decode round, and the per-chunk hook places base pins only. The ~62 MiB
//! placement DMA then happens once per request instead of once per chunk: intermediate registrations
//! only ever owned slots in the gap between a chunk end and the next chunk-start `invalidate_extra`,
//! during which nothing looks anything up.
//!
//! Placement is eviction-aware (XT67 bugfix 2026-12-13): `reset_and_register` snapshots slot
//! ownership right before `reset_after_prefill` wipes it, then `register` re-DMA's exactly the pins
//! whose slot a decode-time eviction clobbered — intact slots stay metadata-only (zero DMA). The
//! first call sees an all-NONE fresh pool and DMAs everything; a decoder recreation likewise
//! re-DMA's everything, so no process-static placement guard is needed. Registration increments
//! `tick` per slot (preload pattern) → tier-1 victims immediately + freq seed 8 on re-DMA; earned
//! freq from touches dominates after the first rounds.
//!
//! Guards: only runs when the ring-keep reset path registered something (`filled > 0` — the
//! full-wipe fallback leaves `filled == 0` and the ring-copy geometry differs); table layers are
//! skipped when not spilled or ring-kept; placement stops at `n_slots` (hot-first order keeps the
//! best partial set). Stats (miss_runs/dma_bytes/dma_s) account the one-time placement DMA.

use crate::decode::N_LAYER;
use crate::moe_cache::MoeCache;
use gpu::Gpu;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// `moe_cache::NONE` is private; the sentinel is `u16::MAX`.
const NONE: u16 = u16::MAX;
/// Freq seed for placed pins — same "proven hot" level as ring-keep registration.
const PIN_SEED_FREQ: u16 = 8;

/// Static popularity table: (layer, top-K expert IDs by decode touches), hot-first order.
/// Ranks 1..34 of L15 and 1..33 of L19 from the 2026-12-13 `MOE_PREFIX_SKEW` aggregate.
const TABLE: [(usize, &[u16]); 2] = [
    (
        15,
        &[
            100, 11, 66, 34, 132, 210, 240, 63, 195, 92, 109, 45, 148, 131, 98, 53, 254, 175, 197,
            160, 180, 112, 82, 194, 74, 192, 169, 217, 232, 41, 151, 30, 99, 129,
        ],
    ),
    (
        19,
        &[
            20, 159, 201, 58, 193, 236, 74, 141, 160, 131, 243, 97, 163, 71, 221, 164, 17, 73, 202,
            139, 36, 125, 72, 144, 57, 117, 33, 2, 176, 207, 43, 89, 199,
        ],
    ),
];

/// XT77 extended table: ranks 35..55 of L15 and 34..50 of L19 by greedy-merge aggregate touches
/// (same `MOE_PREFIX_SKEW` window as `TABLE`; superset-checked against it). Placed past the base
/// band into extension slots when `MOE_PIN_EXT=2` (XT77b: once at request end via
/// [`register_extras`]); the per-chunk mode (`=1`) was removed after measurement.
pub(crate) const EXT_TABLE: [(usize, &[u16]); 2] = [
    (
        15,
        &[
            146, 255, 65, 214, 96, 20, 172, 141, 166, 149, 243, 37, 29, 219, 72, 205, 126, 186,
            188, 238, 24,
        ],
    ),
    (
        19,
        &[
            108, 19, 165, 148, 182, 253, 251, 51, 142, 27, 129, 132, 238, 5, 47, 162, 215,
        ],
    ),
];

/// Slot ownership snapshotted right before `reset_after_prefill` wipes it, so `register` can tell
/// which pin slots a decode-time eviction clobbered (re-DMA them) vs. which still hold their bytes
/// (metadata-only). An empty snapshot makes every pin look clobbered => full DMA (safe default).
static SNAPSHOT: Mutex<Vec<(u16, u16)>> = Mutex::new(Vec::new());
static LOGGED: AtomicBool = AtomicBool::new(false);

static LOGGED_EXT: AtomicBool = AtomicBool::new(false);
fn on() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("MOE_STATIC_PIN").ok().as_deref() == Some("1"))
}

/// XT82 (`MOE_PIN_PERMANENT=1`): the first base-band placement's slot range is
/// recorded as permanent — its registrations survive `reset_after_prefill`
/// (wipe-proof; no snapshot/restore cycle for intact pins). Eviction during
/// decode is unchanged: a clobbered permanent slot re-DMAs at the next
/// `register`, exactly as today. Main-pool slots only (below the ext boundary).
fn permanent() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("MOE_PIN_PERMANENT").ok().as_deref() == Some("1"))
}

/// XT77b gate (default off): `2` = register the extended table once at request end via
/// [`register_extras`] from the preload path before decode rounds. The old per-chunk mode (`1`)
/// was a measured regression and is removed — `1` warns once and behaves as off.
fn ext_mode() -> u8 {
    static F: OnceLock<u8> = OnceLock::new();
    *F.get_or_init(|| {
        let m = std::env::var("MOE_PIN_EXT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        if m == 1 {
            eprintln!("MOE_PIN_EXT=1: per-chunk mode removed (XT77); use 2 for request-end");
        }
        m
    })
}

/// Prefill-runner entry point: snapshot slot ownership, run `reset_after_prefill`, then re-register
/// the pin set. Bundled so the snapshot always precedes the wipe that erases the ownership it needs.
pub(crate) fn reset_and_register(mc: &mut MoeCache, gpu: &Gpu) {
    if on()
        && let Ok(mut g) = SNAPSHOT.lock()
    {
        g.clone_from(&mc.owner);
    }
    mc.reset_after_prefill();
    register(mc, gpu);
}

/// Called by `reset_and_register` right after the wipe: re-register the pin set, re-DMA'ing only
/// slots the pre-reset snapshot showed as clobbered. DMA errors are logged and this pass's
/// registrations rolled back (review R1-1), so the next prefill end re-registers cleanly.
pub(crate) fn register(mc: &mut MoeCache, gpu: &Gpu) {
    place_pins(mc, gpu, false);
}

/// XT77b (`MOE_PIN_EXT=2`): request-end registration — EXT_TABLE only, called once from the
/// preload path (`Decoder::moe_preload`) before decode rounds. No-op unless the mode is 2; same
/// guards and placement walk as [`register`].
pub(crate) fn register_extras(mc: &mut MoeCache, gpu: &Gpu) {
    if ext_mode() != 2 {
        return;
    }
    place_pins(mc, gpu, true);
}

/// Shared placement walk: `extras_only=false` places TABLE (the base band, re-registered after
/// every wipe); `extras_only=true` places EXT_TABLE alone (request-end, XT77b).
fn place_pins(mc: &mut MoeCache, gpu: &Gpu, extras_only: bool) {
    if !on() || mc.filled == 0 {
        return; // gate off, or the full-wipe fallback ran (no ring registration to build on)
    }
    let (_, n_ring) = mc.prefill_ring_info();
    let n_layers = std::env::var("PF_LAYERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(N_LAYER);
    let kept: Vec<usize> = mc
        .spilled
        .iter()
        .copied()
        .filter(|&il| il < n_layers)
        .collect();
    if kept.is_empty() {
        return;
    }
    let keep_from = kept.len().saturating_sub(n_ring);
    // SNAPSHOT tracks base-band slots only; ext slots are never in it, so extras_only
    // skips the consult — a stale index match would skip a DMA the ext slot still needs.
    // Empty snap => every pin re-DMA's (the documented safe default).
    let snap = if extras_only {
        Vec::new()
    } else {
        SNAPSHOT.lock().map(|g| g.clone()).unwrap_or_default()
    };
    let mut jobs = Vec::new();
    let mut dma_bytes = 0u64;
    let mut n_pins = 0usize;
    let filled0 = mc.filled; // rollback baseline for the placement DMA (review R1-1)
    let mut placed: Vec<(u16, u16, u16)> = Vec::new(); // (slot, layer, expert) registered this pass
    // `extras_only` walks EXT_TABLE as the primary set; otherwise TABLE (the base band).
    let base: &[(usize, &[u16])] = if extras_only { &EXT_TABLE } else { &TABLE };
    'layers: for &(il, tbl) in base.iter() {
        let Some(pos) = mc.spilled.iter().position(|&x| x == il) else {
            continue; // layer not spilled under this geometry
        };
        if pos >= keep_from {
            continue; // ring-kept: already fully resident
        }
        let (hb, ho, st) = {
            let Some(cl) = mc.layers[il].as_ref() else {
                continue;
            };
            (cl.host_buf, cl.host_off, cl.stride)
        };
        for &e in tbl {
            if mc.slot_of[il][e as usize] != NONE {
                continue; // already registered this pass (defensive; the wipe clears it)
            }
            if mc.filled >= mc.n_slots {
                break 'layers; // no room left; hot-first order keeps the best partial set
            }
            let slot = mc.filled as u16;
            mc.tick += 1;
            let t = mc.tick;
            mc.filled += 1;
            mc.owner[slot as usize] = (il as u16, e);
            mc.owner_dirty = true; // XT72 v4 audit: pin re-registration mutates owner
            mc.slot_of[il][e as usize] = slot;
            mc.map_set(il, e as usize, slot as u32 + 1);
            mc.last_used[slot as usize] = t;
            placed.push((slot, il as u16, e));
            let (dbuf, doff, dst_base) = mc.slot_dst(slot as u64);
            {
                let cl = mc.layers[il].as_mut().unwrap();
                MoeCache::write_expert_ptrs(
                    cl,
                    e as usize,
                    [dst_base, dst_base + mc.up_off, dst_base + mc.down_off],
                );
            }
            // Re-DMA only if the pre-reset snapshot says this slot no longer holds expert e's bytes.
            let intact = snap.get(slot as usize).copied() == Some((il as u16, e));
            if !intact {
                mc.freq[il][e as usize] = PIN_SEED_FREQ;
                mc.freq_seed(il, e as usize, PIN_SEED_FREQ as u32);
                let offs = [0u64, mc.up_off, mc.down_off];
                for m in 0..3 {
                    jobs.push((hb[m], ho[m] + e as u64 * st[m], dbuf, doff + offs[m], st[m]));
                }
                dma_bytes += st[0] + st[1] + st[2];
            }
            n_pins += 1;
        }
    }
    if !jobs.is_empty() {
        let t0 = Instant::now();
        mc.stats.miss_runs += 1;
        mc.stats.dma_bytes += dma_bytes;
        let r = gpu.run_reusable(&mc.copy_cmd, |rec| {
            rec.cat = gpu::DmaCat::Moe; // XT39 ledger
            for &(sb, so, db, doff, sz) in &jobs {
                rec.copy_raw(sb, so, db, doff, sz);
            }
            rec.barrier();
        });
        mc.stats.dma_s += t0.elapsed().as_secs_f64();
        if let Err(e) = r {
            // R1-1: ownership was committed before the DMA ran; on failure roll every pin this
            // pass registered back to "absent" so the next snapshot sees them clobbered and
            // re-DMA's. The old log-only path left garbage-byte slots registered forever.
            for &(slot, il, e) in &placed {
                mc.unplace_pin(slot, il as usize, e);
            }
            mc.filled = filled0;
            eprintln!(
                "MOE_STATIC_PIN: placement DMA failed: {e}; rolled back {} registrations",
                placed.len()
            );
        }
    }
    if n_pins > 0 && !extras_only && !LOGGED.load(Ordering::Relaxed) {
        LOGGED.store(true, Ordering::Relaxed);
        eprintln!(
            "MOE_STATIC_PIN: {} pins registered (L15x34/L19x33), dma {:.1} MiB, filled={}",
            n_pins,
            dma_bytes as f64 / (1024.0 * 1024.0),
            mc.filled
        );
    }
    if !extras_only && permanent() && mc.perm_range.0 == mc.perm_range.1 && !placed.is_empty() {
        let start = placed.first().unwrap().0;
        let end = (placed.last().unwrap().0 + 1).min(mc.ext_pool_boundary());
        // A rolled-back placement (DMA failure) unregisters its pins; only
        // record the range when the placement actually stuck.
        let stuck = placed
            .iter()
            .all(|&(s, il, e)| mc.slot_of[il as usize][e as usize] == s);
        if stuck && end > start {
            mc.perm_range = (start, end);
            eprintln!(
                "MOE_PIN_PERMANENT: base pins slots [{start}, {end}) wipe-proof (eviction unchanged)"
            );
        }
    }
    if n_pins > 0 && extras_only && !LOGGED_EXT.load(Ordering::Relaxed) {
        LOGGED_EXT.store(true, Ordering::Relaxed);
        eprintln!(
            "MOE_PIN_EXT(end): {} pins registered (L15x21/L19x17), dma {:.1} MiB, filled={}",
            n_pins,
            dma_bytes as f64 / (1024.0 * 1024.0),
            mc.filled
        );
    }
}
