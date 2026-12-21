//! XT78 dynamic expert pinning (`MOE_DYNAMIC_PIN=1`, default OFF): the request-end extended-band
//! registration takes its expert IDs from live touch frequency instead of the static
//! [`crate::moe_static_pin::EXT_TABLE`].
//!
//! Lifecycle (XT78 fact-find, 2026-12-14): the ext band `[ext_n_pool, n_slots_max)` is cleared at
//! every prefill chunk start (`invalidate_scratch_caches` → `MoeCache::invalidate_extra`, which
//! rewinds `filled` to the pool boundary) and re-registered once per request at prompt end
//! (`Machine::prompt_done` → `Decoder::moe_preload` → XT77b `register_extras`). The single
//! "MOE_PIN_EXT(end)" log line in the XT79 window was the one-shot `LOGGED_EXT` guard, not
//! once-per-process registration. Dynamic mode therefore needs no demote primitive (Variant A):
//! every request re-selects from scratch and the previous request's picks simply age out with
//! the band. XT78 v2.1: a request that runs zero prefill chunks (warm full-prefix hit) never
//! invalidates the band, so [`repin`] skips when the band epoch is unchanged since the last
//! repin — re-pinning over the still-registered picks would bump-allocate past them (~38 slots
//! per warm request leak); the previous picks remain valid for identical-content resends.
//!
//! Selection: per `EXT_TABLE` layer, top-K by host effective freq ([`MoeCache::freq`] — the XT74
//! lazy-decay mirror of the device counters) among experts not already registered
//! (`slot_of == NONE`; with `MOE_STATIC_PIN=1` that excludes the base TABLE, so picks land just
//! past it), K = the layer's `EXT_TABLE` length (same budget as static). Ties and all-zero freq
//! fall back to the static `EXT_TABLE` rank as a cold-start prior, then expert id — deterministic.
//! Placed pins get an XT67-style seed on DMA — `clamp(current, PIN_SEED_FREQ, SEED_CAP)`
//! (XT78 v2.1: the floor protects cold picks from immediate eviction and accumulated popularity
//! survives re-pinning, while the cap bounds lock-in of once-hot experts).
//!
//! Runs after XT77b `register_extras` in the same hook: with `MOE_PIN_EXT=2` also set, static
//! extras register first and dynamic tops up whatever budget remains; for a pure dynamic window,
//! leave `MOE_PIN_EXT` unset. Layers outside `EXT_TABLE` (e.g. spill layers 20/24) stay unpinned,
//! matching the static scope.
//!
//! Determinism: pin state is residency metadata only — expert bytes are identical regardless of
//! residency; the greedy identity canary is expected to hold.

use crate::decode::N_LAYER;
use crate::moe::N_EXPERT;
use crate::moe_cache::MoeCache;
use crate::moe_static_pin::EXT_TABLE;
use gpu::Gpu;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
const N_EXP: usize = N_EXPERT as usize;
/// `moe_cache::NONE` is private; the sentinel is `u16::MAX`.
const NONE: u16 = u16::MAX;
/// Victim-protection floor for placed pins — same "proven hot" level as the XT67 static
/// pins; [`pin_seed`] raises a pin's counter to at least this, never lowers it.
const PIN_SEED_FREQ: u16 = 8;
/// Upper bound for [`pin_seed`]: accumulated freq above this is clamped so a once-hot expert
/// cannot become practically unevictable and self-perpetuating in selections under always-on
/// serving. Post-decay freqs cluster 0–2 per `pick_victim`; 64 keeps strong victim protection
/// while bounding lock-in.
const SEED_CAP: u16 = 64;
/// Prior rank of an expert absent from its layer's `EXT_TABLE` (worst tie-break).
pub(crate) const NO_PRIOR: u16 = u16::MAX;

/// Strict opt-in gate, same semantics as `attn::sparse`'s `xt_opt_in` (only `"1"` enables).
fn strict_one(var: Option<&str>) -> bool {
    var == Some("1")
}

fn on() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| strict_one(std::env::var("MOE_DYNAMIC_PIN").ok().as_deref()))
}

/// Cold-start prior / tie-break row: position of each expert in its layer's `EXT_TABLE`
/// (hot-first), [`NO_PRIOR`] when the expert is not in the table.
fn ext_prior_row(il: usize) -> Vec<u16> {
    let mut row = vec![NO_PRIOR; N_EXP];
    if let Some(&(_, tbl)) = EXT_TABLE.iter().find(|&&(l, _)| l == il) {
        for (r, &e) in tbl.iter().enumerate() {
            row[e as usize] = r as u16;
        }
    }
    row
}

/// Pure selection: up to `k` eligible experts ordered by (freq desc, static ext rank asc,
/// expert id asc). No cache state — unit-tested below.
pub(crate) fn select_top_k(freq: &[u16], eligible: &[bool], prior: &[u16], k: usize) -> Vec<u16> {
    let mut idx: Vec<usize> = (0..freq.len()).filter(|&e| eligible[e]).collect();
    idx.sort_by_key(|&e| (std::cmp::Reverse(freq[e]), prior[e], e));
    idx.truncate(k);
    idx.iter().map(|&e| e as u16).collect()
}

/// Seed value for a placed pin (XT78 v2.1): `clamp(current, PIN_SEED_FREQ, SEED_CAP)` — the
/// floor keeps victim protection for cold picks, already-accumulated popularity survives
/// re-pinning, and the cap bounds lock-in of once-hot experts. Pure; unit-tested below.
fn pin_seed(current: u16) -> u16 {
    current.clamp(PIN_SEED_FREQ, SEED_CAP)
}

/// Bumped by every ext-band invalidation (`MoeCache::invalidate_extra` /
/// `reset_after_prefill`). The machine is single-threaded at prompt time; SeqCst used
/// consistently for all epoch atomics.
static BAND_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Band epoch at the last completed repin; `u64::MAX` sentinel = never repinned (cannot
/// collide with a realistic epoch count).
static LAST_REPIN_EPOCH: AtomicU64 = AtomicU64::new(u64::MAX);

/// Called by `MoeCache::invalidate_extra` / `reset_after_prefill`: the ext band was wiped, so
/// the next [`repin`] must run (bump allocation into the rewound band is clean again).
pub(crate) fn note_band_invalidation() {
    BAND_EPOCH.fetch_add(1, Ordering::SeqCst);
}

/// Pure epoch guard: repin only when the band changed since the last repin. Unit-tested below.
fn should_repin(last: u64, cur: u64) -> bool {
    last != cur
}
/// Request-end hook, called from `Decoder::moe_preload` next to the XT77b `register_extras`:
/// re-select the ext-band pin set from live touch frequency and register it. The band was cleared
/// by this request's first prefill chunk (`invalidate_extra`), so every registration is a fresh
/// allocation + DMA — the same lifecycle as the static `EXT_TABLE` path, minus its snapshot check.
/// No-op unless `MOE_DYNAMIC_PIN=1`. Never fails: DMA errors log and the next request retries.
pub(crate) fn repin(mc: &mut MoeCache, gpu: &Gpu) {
    if !on() || mc.filled == 0 {
        return; // gate off, or the full-wipe fallback ran (no ring registration to build on)
    }
    let epoch = BAND_EPOCH.load(Ordering::SeqCst);
    if !should_repin(LAST_REPIN_EPOCH.load(Ordering::SeqCst), epoch) {
        eprintln!("MOE_DYNAMIC_PIN: skip repin (band unchanged since last)");
        return;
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
    let mut jobs = Vec::new();
    let mut dma_bytes = 0u64;
    let mut per_layer: Vec<(usize, usize)> = Vec::new();
    let filled0 = mc.filled; // rollback baseline for the placement DMA (review R1-5)
    let mut placed: Vec<(u16, u16, u16)> = Vec::new(); // (slot, layer, expert) registered this pass
    'layers: for (ext_idx, &(il, tbl)) in EXT_TABLE.iter().enumerate() {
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
        // Selection reads the host freq mirror as-is (refreshed by decode-time misses / sync_map);
        // already-registered experts (base TABLE pins, static extras) are ineligible.
        let eligible: Vec<bool> = (0..N_EXP).map(|e| mc.slot_of[il][e] == NONE).collect();
        // XT78 v3 selection options (both default-off): K budget override, and optional
        // MOE_PIN_HIST_N ranking over the pre-seed snapshot ring; unset = live freq as before.
        let k =
            crate::moe_pin_select::budget_for(crate::moe_pin_select::config(), ext_idx, tbl.len());
        let prior = ext_prior_row(il);
        let picks = match crate::moe_pin_select::snapshot_and_aggregate(ext_idx, &mc.freq[il]) {
            Some(agg) => crate::moe_pin_select::select_top_k_agg(&agg, &eligible, &prior, k),
            None => select_top_k(&mc.freq[il], &eligible, &prior, k),
        };
        let mut n_pins = 0usize;
        for &e in &picks {
            if mc.filled >= mc.n_slots {
                break 'layers; // no room left
            }
            let slot = mc.filled as u16;
            mc.tick += 1;
            let t = mc.tick;
            mc.filled += 1;
            mc.owner[slot as usize] = (il as u16, e);
            mc.owner_dirty = true; // XT72 v4 audit: pin registration mutates owner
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
            let seed = pin_seed(mc.freq[il][e as usize]);
            mc.freq[il][e as usize] = seed;
            mc.freq_seed(il, e as usize, seed as u32);
            let offs = [0u64, mc.up_off, mc.down_off];
            for m in 0..3 {
                jobs.push((hb[m], ho[m] + e as u64 * st[m], dbuf, doff + offs[m], st[m]));
            }
            dma_bytes += st[0] + st[1] + st[2];
            n_pins += 1;
        }
        if n_pins > 0 {
            per_layer.push((il, n_pins));
        }
    }
    let mut dma_failed = false;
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
            dma_failed = true;
            // R1-5: roll back this pass's registrations so the retry re-selects cleanly instead
            // of bump-allocating past garbage-byte slots that stay registered (and ineligible)
            // until the next full wipe — ~38 slots leaked per failed attempt otherwise.
            for &(slot, il, e) in &placed {
                mc.unplace_pin(slot, il as usize, e);
            }
            mc.filled = filled0;
            eprintln!(
                "MOE_DYNAMIC_PIN: placement DMA failed: {e}; rolled back {} registrations",
                placed.len()
            );
        }
    }
    let total: usize = per_layer.iter().map(|&(_, n)| n).sum();
    if total > 0 {
        // Per-request liveness line (measurement windows gate on it): unlike the static pins'
        // one-shot log, this repeats so a window can confirm per-request re-registration.
        let parts: Vec<String> = per_layer
            .iter()
            .map(|&(il, n)| format!("L{il}x{n}"))
            .collect();
        eprintln!(
            "MOE_DYNAMIC_PIN: repin {} pins ({}), dma {:.1} MiB, filled={}",
            total,
            parts.join("/"),
            dma_bytes as f64 / (1024.0 * 1024.0),
            mc.filled
        );
    }
    if !dma_failed {
        // Record the epoch only after a clean placement walk: a DMA failure keeps the epoch
        // stale so the next request retries (module-doc contract).
        LAST_REPIN_EPOCH.store(epoch, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn freq_row(pairs: &[(usize, u16)]) -> Vec<u16> {
        let mut row = vec![0u16; N_EXP];
        for &(e, v) in pairs {
            row[e] = v;
        }
        row
    }

    fn all_eligible() -> Vec<bool> {
        vec![true; N_EXP]
    }

    #[test]
    fn strict_one_gate_semantics() {
        assert!(strict_one(Some("1")));
        assert!(!strict_one(Some("0")));
        assert!(!strict_one(Some("true")));
        assert!(!strict_one(Some("2")));
        assert!(!strict_one(Some("")));
        assert!(!strict_one(None));
    }

    #[test]
    fn top_k_picks_hottest_within_budget() {
        let freq = freq_row(&[(7, 5), (3, 9), (11, 1), (42, 5)]);
        let prior = vec![NO_PRIOR; N_EXP];
        let picks = select_top_k(&freq, &all_eligible(), &prior, 2);
        assert_eq!(picks, vec![3, 7]); // 9, then the 5-tie broken by expert id (7 < 42)
    }

    #[test]
    fn top_k_ties_break_by_prior_then_id() {
        // Equal freq: expert 200 has static prior rank 0, expert 9 has none (NO_PRIOR).
        let freq = freq_row(&[(9, 4), (200, 4)]);
        let mut prior = vec![NO_PRIOR; N_EXP];
        prior[200] = 0;
        let picks = select_top_k(&freq, &all_eligible(), &prior, 2);
        assert_eq!(picks, vec![200, 9]);
        // Same freq, no prior anywhere: expert id asc decides.
        let picks = select_top_k(&freq, &all_eligible(), &vec![NO_PRIOR; N_EXP], 2);
        assert_eq!(picks, vec![9, 200]);
    }

    #[test]
    fn top_k_skips_ineligible() {
        let freq = freq_row(&[(5, 99), (6, 3)]);
        let mut eligible = all_eligible();
        eligible[5] = false; // already registered (e.g. a base TABLE pin)
        let picks = select_top_k(&freq, &eligible, &vec![NO_PRIOR; N_EXP], 4);
        assert_eq!(picks.len(), 4); // budget still filled from the remaining experts
        assert_eq!(picks[0], 6); // hottest eligible
        assert!(!picks.contains(&5)); // ineligible despite the top freq (99)
    }

    #[test]
    fn top_k_zero_freq_falls_back_to_static_prior() {
        // Cold start (no decode yet): all freq zero -> pure EXT_TABLE rank order.
        let freq = freq_row(&[]);
        let mut prior = vec![NO_PRIOR; N_EXP];
        for (r, &e) in [10u16, 20, 30].iter().enumerate() {
            prior[e as usize] = r as u16;
        }
        let picks = select_top_k(&freq, &all_eligible(), &prior, 2);
        assert_eq!(picks, vec![10, 20]);
    }

    #[test]
    fn ext_prior_row_matches_table() {
        for &(il, tbl) in EXT_TABLE.iter() {
            let row = ext_prior_row(il);
            for (r, &e) in tbl.iter().enumerate() {
                assert_eq!(row[e as usize], r as u16, "L{il} expert {e} rank {r}");
            }
            // An expert outside the table keeps NO_PRIOR.
            let outside = (0..N_EXP).find(|&e| !tbl.contains(&(e as u16))).unwrap();
            assert_eq!(row[outside], NO_PRIOR);
        }
    }

    #[test]
    fn pin_seed_preserves_popularity_with_floor() {
        // XT78 v2.1: accumulated popularity above the floor survives re-pinning, up to SEED_CAP.
        assert_eq!(pin_seed(50), 50);
        assert_eq!(pin_seed(PIN_SEED_FREQ + 1), PIN_SEED_FREQ + 1);
        assert_eq!(pin_seed(SEED_CAP), SEED_CAP);
        // Once-hot expert: freq far above the cap is clamped (bounds lock-in).
        assert_eq!(pin_seed(5000), SEED_CAP);
        // At or below the floor: victim-protection floor applies (incl. cold 0).
        assert_eq!(pin_seed(PIN_SEED_FREQ), PIN_SEED_FREQ);
        assert_eq!(pin_seed(3), PIN_SEED_FREQ);
        assert_eq!(pin_seed(0), PIN_SEED_FREQ);
    }

    #[test]
    fn epoch_guard_skips_only_unchanged_band() {
        // Never repinned (sentinel): the first repin always runs.
        assert!(should_repin(u64::MAX, 0));
        // Band invalidated since the last repin: repin runs.
        assert!(should_repin(3, 4));
        // No invalidation since the last repin (warm full-prefix hit): skip.
        assert!(!should_repin(7, 7));
    }
}
