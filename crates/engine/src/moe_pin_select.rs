//! XT78 v3 selection options for dynamic expert pinning ([`crate::moe_dynamic_pin`]) — both
//! default OFF, selection-only (residency never affects numerics; the greedy identity canary
//! must hold with either env set):
//!
//! - `MOE_PIN_HIST_N=<n>` (n ≥ 2; unset/1/invalid = current single-snapshot behavior): keep a
//!   ring of the last `n` pre-seed snapshots of the host freq mirror per selection layer and
//!   rank candidates by the element-wise SUM over the ring instead of the live `mc.freq` alone.
//!   Snapshots are taken at repin time BEFORE any seed writes, so they capture touch history;
//!   tie/all-zero aggregates fall back exactly as the single-snapshot path (static `EXT_TABLE`
//!   prior rank, then expert id). Deterministic given the same request sequence.
//! - `MOE_PIN_K="<k15>,<k19>"`: per-layer selection budget override, positional over `EXT_TABLE`
//!   entries (L15, L19); strict parse = exactly two comma-separated positive integers ≤ 256.
//!   Unset → the layers' `EXT_TABLE` lengths (21/17) as today; set-but-invalid → one WARN line
//!   naming the bad value and current behavior. With `MOE_PIN_HIST_N` active, ranking uses
//!   aggregates but K semantics are unchanged.

use std::sync::{Mutex, OnceLock};

/// Upper bound for a [`parse_pin_k`] budget (the expert-id space).
const K_MAX: usize = crate::moe::N_EXPERT as usize;

/// Parse `MOE_PIN_HIST_N`: `n >= 2` enables the snapshot ring; unset/1/invalid → `None`
/// (current single-snapshot behavior, silently — no WARN per spec). Pure; unit-tested below.
fn parse_hist_n(var: Option<&str>) -> Option<usize> {
    match var?.parse::<usize>() {
        Ok(n) if n >= 2 => Some(n),
        _ => None,
    }
}

/// Strict parse of `MOE_PIN_K`: exactly two comma-separated positive integers ≤ [`K_MAX`],
/// no whitespace tolerance. Pure; unit-tested below.
fn parse_pin_k(v: &str) -> Option<[usize; 2]> {
    let mut it = v.split(',');
    let a = it.next()?.parse::<usize>().ok()?;
    let b = it.next()?.parse::<usize>().ok()?;
    if it.next().is_some() || a == 0 || b == 0 || a > K_MAX || b > K_MAX {
        return None;
    }
    Some([a, b])
}

/// Resolved env config, parsed once per process (the invalid-`MOE_PIN_K` WARN fires exactly once).
pub(crate) struct SelectConfig {
    /// `MOE_PIN_HIST_N` ring size; 0 = off (single-snapshot behavior).
    hist_n: usize,
    /// `MOE_PIN_K` per-`EXT_TABLE`-entry budget override, if valid.
    k: Option<[usize; 2]>,
}

pub(crate) fn config() -> &'static SelectConfig {
    static C: OnceLock<SelectConfig> = OnceLock::new();
    C.get_or_init(|| {
        let hist_n = parse_hist_n(std::env::var("MOE_PIN_HIST_N").ok().as_deref()).unwrap_or(0);
        let k = match std::env::var("MOE_PIN_K") {
            Ok(v) => match parse_pin_k(&v) {
                Some(k) => Some(k),
                None => {
                    eprintln!("MOE_PIN_K: invalid value {:?} — using EXT_TABLE budgets", v);
                    None
                }
            },
            Err(_) => None,
        };
        // XT78 v3.1 liveness line: measurement windows fingerprint variant arms from the
        // resolved values. Fires exactly once per process; config() is only reachable via
        // moe_dynamic_pin::repin (gated on MOE_DYNAMIC_PIN=1), so it never fires with the
        // dynamic-pin feature off.
        let k_dbg = match k {
            Some([a, b]) => format!("{a},{b}"),
            None => "default".to_string(),
        };
        eprintln!("MOE_PIN_SELECT: hist_n={} k={}", hist_n, k_dbg);
        SelectConfig { hist_n, k }
    })
}

/// Per-layer selection budget: the `MOE_PIN_K` override for this `EXT_TABLE` entry when valid,
/// else the layer's `EXT_TABLE` length (current behavior). Pure; unit-tested below.
pub(crate) fn budget_for(cfg: &SelectConfig, ext_idx: usize, default_k: usize) -> usize {
    cfg.k.map(|k| k[ext_idx]).unwrap_or(default_k)
}

/// Ring of pre-seed snapshots of one selection layer's freq mirror (u16 → u32 widening).
struct FreqRing {
    n: usize,
    /// Snapshots taken so far, capped at `n` (rows fill slots 0..filled in order).
    filled: usize,
    next: usize,
    rows: Vec<Vec<u32>>,
}

impl FreqRing {
    fn new(n: usize) -> Self {
        FreqRing {
            n,
            filled: 0,
            next: 0,
            rows: vec![Vec::new(); n],
        }
    }

    /// Snapshot `freq` into the next slot and rotate. Pure state transition; unit-tested below.
    fn push(&mut self, freq: &[u16]) {
        debug_assert_eq!(freq.len(), K_MAX);
        let row = &mut self.rows[self.next];
        row.clear();
        row.extend(freq.iter().map(|&f| f as u32));
        self.next = (self.next + 1) % self.n;
        self.filled = (self.filled + 1).min(self.n);
    }

    /// Element-wise saturating sum over the last `filled` snapshots. Pure; unit-tested below.
    fn aggregate(&self) -> Vec<u32> {
        let mut agg = vec![0u32; K_MAX];
        for row in self.rows.iter().take(self.filled) {
            for (a, &b) in agg.iter_mut().zip(row.iter()) {
                *a = a.saturating_add(b);
            }
        }
        agg
    }
}

/// Ring state per `EXT_TABLE` entry (index-aligned), created lazily on first snapshot.
static RINGS: OnceLock<Mutex<Vec<FreqRing>>> = OnceLock::new();

/// Hook for [`crate::moe_dynamic_pin::repin`], called BEFORE the seed writes of a repin:
/// when `MOE_PIN_HIST_N` is active, snapshot this layer's live freq and return the ring
/// aggregate; otherwise `None` (caller keeps the single-snapshot path).
pub(crate) fn snapshot_and_aggregate(ext_idx: usize, freq: &[u16]) -> Option<Vec<u32>> {
    let cfg = config();
    if cfg.hist_n == 0 {
        return None;
    }
    let mut rings = RINGS
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    while rings.len() <= ext_idx {
        rings.push(FreqRing::new(cfg.hist_n));
    }
    rings[ext_idx].push(freq);
    Some(rings[ext_idx].aggregate())
}

/// Pure selection over u32 aggregate scores with the exact ordering of
/// [`crate::moe_dynamic_pin::select_top_k`]: score desc, static `EXT_TABLE` prior rank asc,
/// expert id asc. All-zero aggregates therefore fall back identically to today. Unit-tested below.
pub(crate) fn select_top_k_agg(
    agg: &[u32],
    eligible: &[bool],
    prior: &[u16],
    k: usize,
) -> Vec<u16> {
    let mut idx: Vec<usize> = (0..agg.len()).filter(|&e| eligible[e]).collect();
    idx.sort_by_key(|&e| (std::cmp::Reverse(agg[e]), prior[e], e));
    idx.truncate(k);
    idx.iter().map(|&e| e as u16).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe_dynamic_pin::{NO_PRIOR, select_top_k};

    fn freq_row(pairs: &[(usize, u16)]) -> Vec<u16> {
        let mut row = vec![0u16; K_MAX];
        for &(e, v) in pairs {
            row[e] = v;
        }
        row
    }

    fn all_eligible() -> Vec<bool> {
        vec![true; K_MAX]
    }

    #[test]
    fn hist_n_parse_gates_on_two_and_up() {
        assert_eq!(parse_hist_n(Some("2")), Some(2));
        assert_eq!(parse_hist_n(Some("64")), Some(64));
        // Unset / 1 / invalid all mean "current single-snapshot behavior".
        assert_eq!(parse_hist_n(None), None);
        assert_eq!(parse_hist_n(Some("1")), None);
        assert_eq!(parse_hist_n(Some("0")), None);
        assert_eq!(parse_hist_n(Some("-3")), None);
        assert_eq!(parse_hist_n(Some("2.5")), None);
        assert_eq!(parse_hist_n(Some("abc")), None);
        assert_eq!(parse_hist_n(Some("")), None);
    }

    #[test]
    fn pin_k_parse_strict_two_positives() {
        assert_eq!(parse_pin_k("21,17"), Some([21, 17]));
        assert_eq!(parse_pin_k("1,256"), Some([1, K_MAX]));
        // Invalid: zero, over cap, non-numeric, wrong field count, whitespace.
        assert_eq!(parse_pin_k("0,17"), None);
        assert_eq!(parse_pin_k("21,0"), None);
        assert_eq!(parse_pin_k("257,17"), None);
        assert_eq!(parse_pin_k("21,257"), None);
        assert_eq!(parse_pin_k("abc,17"), None);
        assert_eq!(parse_pin_k("21"), None);
        assert_eq!(parse_pin_k("21,17,5"), None);
        assert_eq!(parse_pin_k("21,"), None);
        assert_eq!(parse_pin_k(",17"), None);
        assert_eq!(parse_pin_k(""), None);
        assert_eq!(parse_pin_k(" 21,17"), None);
        assert_eq!(parse_pin_k("-1,5"), None);
    }

    #[test]
    fn budget_override_or_default() {
        let cfg = SelectConfig {
            hist_n: 0,
            k: Some([30, 12]),
        };
        assert_eq!(budget_for(&cfg, 0, 21), 30);
        assert_eq!(budget_for(&cfg, 1, 17), 12);
        // Unset override: EXT_TABLE lengths as today.
        let plain = SelectConfig { hist_n: 0, k: None };
        assert_eq!(budget_for(&plain, 0, 21), 21);
        assert_eq!(budget_for(&plain, 1, 17), 17);
    }

    #[test]
    fn ring_aggregate_sums_and_rotates() {
        let mut ring = FreqRing::new(3);
        let a = freq_row(&[(1, 5), (2, 7)]);
        let b = freq_row(&[(1, 3), (2, 1)]);
        let c = freq_row(&[(1, 9), (3, 2)]);
        ring.push(&a);
        assert_eq!(ring.aggregate()[1], 5); // one snapshot: aggregate == that snapshot
        ring.push(&b);
        assert_eq!((ring.aggregate()[1], ring.aggregate()[2]), (8, 8));
        ring.push(&c);
        assert_eq!(
            (
                ring.aggregate()[1],
                ring.aggregate()[2],
                ring.aggregate()[3]
            ),
            (17, 8, 2)
        );
        // Rotation: the fourth push replaces the oldest slot, not the newest.
        let d = freq_row(&[(1, 1)]);
        ring.push(&d);
        assert_eq!(ring.aggregate()[1], 3 + 9 + 1); // b + c + d; a evicted
        assert_eq!(ring.filled, 3);
    }

    #[test]
    fn ring_aggregate_is_deterministic() {
        let seq: Vec<Vec<u16>> = (0..5)
            .map(|i| freq_row(&[(i % K_MAX, (i as u16) * 7 + 3)]))
            .collect();
        let run = |n: usize| {
            let mut ring = FreqRing::new(n);
            for f in &seq {
                ring.push(f);
            }
            ring.aggregate()
        };
        assert_eq!(run(2), run(2));
        assert_eq!(run(4), run(4));
        // n=2 keeps only the last two snapshots; n=4 keeps four — different aggregates.
        assert_ne!(run(2), run(4));
    }

    #[test]
    fn agg_ranking_matches_single_snapshot_order() {
        // With one snapshot per repin the aggregate path must reproduce select_top_k exactly.
        let freq = freq_row(&[(7, 5), (3, 9), (11, 1), (42, 5), (200, 9)]);
        let mut prior = vec![NO_PRIOR; K_MAX];
        prior[200] = 0;
        let eligible = all_eligible();
        let agg: Vec<u32> = freq.iter().map(|&f| f as u32).collect();
        assert_eq!(
            select_top_k_agg(&agg, &eligible, &prior, 5),
            select_top_k(&freq, &eligible, &prior, 5)
        );
    }

    #[test]
    fn agg_zero_falls_back_to_prior_then_id() {
        // All-zero aggregate (cold start): pure EXT_TABLE prior rank order, then expert id —
        // identical fallback semantics to the single-snapshot path.
        let mut prior = vec![NO_PRIOR; K_MAX];
        for (r, &e) in [10u16, 20, 30].iter().enumerate() {
            prior[e as usize] = r as u16;
        }
        let picks = select_top_k_agg(&vec![0u32; K_MAX], &all_eligible(), &prior, 2);
        assert_eq!(picks, vec![10, 20]);
        // No prior anywhere: expert id asc decides.
        let picks = select_top_k_agg(
            &vec![0u32; K_MAX],
            &all_eligible(),
            &vec![NO_PRIOR; K_MAX],
            2,
        );
        assert_eq!(picks, vec![0, 1]);
    }

    #[test]
    fn agg_ranking_skips_ineligible() {
        let mut eligible = all_eligible();
        eligible[5] = false;
        let mut agg = vec![0u32; K_MAX];
        agg[5] = 99; // hottest, but already registered
        agg[6] = 3;
        let picks = select_top_k_agg(&agg, &eligible, &vec![NO_PRIOR; K_MAX], 4);
        assert_eq!(picks.len(), 4);
        assert_eq!(picks[0], 6);
        assert!(!picks.contains(&5));
    }
}
