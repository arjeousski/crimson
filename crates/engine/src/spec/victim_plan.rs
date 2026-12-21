//! XT85-trim: the pure victim-fate planner for the park victim retry — no decoder or
//! shelf access, so the escalation policy is unit-testable without a GPU. The executor
//! lives in [`super::victim`].

use std::collections::HashMap;

/// Per-candidate planning inputs, collected by [`super::victim`] in retention order
/// (least valuable first). `trim_cut` is the largest protected checkpoint below the
/// entry's length — the suffix floor a trim may cut back to; None marks an untrimmable
/// candidate (handed entries, or no boundary checkpoint below the end). `trim_pages`
/// and `trim_slots` are what trimming to it releases.
pub(super) struct VictimInput {
    /// Unprotected-checkpoint bytes thinnable without losing any KV page.
    pub(super) thinnable: u64,
    /// Number of those checkpoints (each worth one slot).
    pub(super) n_drop: usize,
    /// Slot-buffer bytes the entry holds (freed in full on eviction).
    pub(super) slots: u64,
    /// Page-store ids the entry references (shared pages ride with every referrer).
    pub(super) pages: Vec<usize>,
    pub(super) trim_cut: Option<u32>,
    pub(super) trim_pages: Vec<usize>,
    pub(super) trim_slots: usize,
}

/// Planned victim fates — positions into the candidate array, mutually exclusive per
/// position; `trim_freed`/`evict_freed` are the planned physical credits.
pub(super) struct VictimPlan {
    /// (candidate position, number of unprotected checkpoints to drop).
    pub(super) thin: Vec<(usize, usize)>,
    /// (candidate position, checkpoint to trim the suffix back to).
    pub(super) trim: Vec<(usize, u32)>,
    pub(super) evict: Vec<usize>,
    pub(super) trim_freed: u64,
    pub(super) evict_freed: u64,
}

/// XT85-#2/#5 + XT85-trim: pure victim-fate planner with physical accounting.
///
/// Preference follows the caller's candidate order (least valuable first). Phase 1
/// thins while thinning alone can reach `short` (it preserves KV resumability),
/// crediting only as many checkpoints per entry as `short` needs (B3 — a partial drop
/// for the crossing entry). Otherwise an escalation walk assigns each candidate TRIM
/// when trimming it preserves resumability AND the optimistic remainder can still
/// reach `short`; otherwise EVICT. Physical accounting throughout: a page contributes
/// only when its LAST referrer releases it (shared pages free nothing while another
/// referrer lives), and the seq Vec is plain host malloc the ledger never tracked.
/// Returns None when even every trim + eviction falls short of `short`: freeing would
/// be futile (the refusal stands either way), so nothing is destroyed (XT85-R3's
/// guarantee, now on physical accounting).
pub(super) fn plan_victim_fates(
    cands: &[VictimInput],
    slot: u64,
    page_ref_size: &dyn Fn(usize) -> Option<(u32, u64)>,
    short: u64,
) -> Option<VictimPlan> {
    let n = cands.len();
    // Virtual refcounts seeded from the store's current refs. Each page's bytes ride
    // along with its refs so the walk never re-queries the store for a page it has seen.
    let mut vrefs: HashMap<usize, (u32, u64)> = HashMap::new();
    for c in cands {
        for &id in &c.pages {
            vrefs
                .entry(id)
                .or_insert_with(|| page_ref_size(id).unwrap_or((0, 0)));
        }
    }
    // Phase 1 — thinning alone first (the cheap phase, preserving everything else),
    // with partial per-entry counts where `short` lands between checkpoints (B3): an
    // entry is fully thinned only when its whole thinnable bytes fit under `short`.
    let total_thinnable: u64 = cands.iter().map(|c| c.thinnable).sum();
    if total_thinnable >= short {
        let mut freed = 0u64;
        let mut thin = Vec::new();
        for (i, c) in cands.iter().enumerate() {
            if freed >= short {
                break;
            }
            let need = short - freed;
            // thinnable > need implies slot >= 1 (thinnable is n_drop * slot).
            let k = if c.thinnable <= need {
                c.n_drop
            } else {
                (need.div_ceil(slot).min(c.n_drop as u64)) as usize
            };
            thin.push((i, k));
            freed += k as u64 * slot;
        }
        return Some(VictimPlan {
            thin,
            trim: Vec::new(),
            evict: Vec::new(),
            trim_freed: 0,
            evict_freed: 0,
        });
    }
    // Optimistic per-candidate ceiling: slots + every referenced page's bytes (shared
    // pages counted per referrer — an over-estimate, so the feasibility check below is
    // conservative in the safe direction). Suffix sums drive the trim-vs-evict choice.
    let mut suff = vec![0u64; n + 1];
    for i in (0..n).rev() {
        let ub: u64 = cands[i].slots
            + cands[i]
                .pages
                .iter()
                .map(|&id| page_ref_size(id).map_or(0, |(_, b)| b))
                .sum::<u64>();
        suff[i] = suff[i + 1] + ub;
    }
    let mut prefix = 0u64;
    let mut trim = Vec::new();
    let mut evict = Vec::new();
    let mut trim_freed = 0u64;
    let mut evict_freed = 0u64;
    for i in 0..n {
        let c = &cands[i];
        if let Some(cut) = c.trim_cut {
            // Read-only contribution: tail slots + the tail pages whose refs would drop
            // to 0. A page shared with a later candidate's retained prefix keeps its
            // refs above zero and credits at that candidate's release instead.
            let tc: u64 = c.trim_slots as u64 * slot
                + c.trim_pages
                    .iter()
                    .map(|&id| match vrefs.get(&id) {
                        Some((1, bytes)) => *bytes,
                        _ => 0,
                    })
                    .sum::<u64>();
            if prefix + tc + suff[i + 1] >= short {
                // Commit the trim: release the tail refs (buffers free at the last referrer).
                for &id in &c.trim_pages {
                    if let Some((r, _)) = vrefs.get_mut(&id) {
                        *r = r.saturating_sub(1);
                    }
                }
                prefix += tc;
                trim_freed += tc;
                trim.push((i, cut));
                if prefix >= short {
                    break;
                }
                continue;
            }
            // Trimming would leave `short` unreachable — the entry must go whole.
        }
        let ec: u64 = c.slots
            + c.pages
                .iter()
                .map(|&id| match vrefs.get(&id) {
                    Some((1, bytes)) => *bytes,
                    _ => 0,
                })
                .sum::<u64>();
        for &id in &c.pages {
            if let Some((r, _)) = vrefs.get_mut(&id) {
                *r = r.saturating_sub(1);
            }
        }
        prefix += ec;
        evict_freed += ec;
        evict.push(i);
        if prefix >= short {
            break;
        }
    }
    if prefix >= short {
        Some(VictimPlan {
            thin: Vec::new(),
            trim,
            evict,
            trim_freed,
            evict_freed,
        })
    } else {
        // Even every trim + eviction falls short — futile; destroy nothing.
        None
    }
}


/// XT85-grace (soft recency protection): candidates whose `used` stamp sits within `grace`
/// clock ticks of the shelf's newest go to the BACK of victim order; retention order within
/// each group is preserved. `grace = 0` disables it (pure retention order). A deprioritization,
/// never an exemption: fresh entries are still victimized when stale ones cannot reach `short`
/// — the walk's futility check is order-independent, so this only changes WHICH entries absorb
/// the damage, never whether a rescue is possible.
pub(super) fn grace_order(cand: &[usize], used: &[u64], now: u64, grace: u64) -> Vec<usize> {
    if grace == 0 {
        return cand.to_vec();
    }
    let (mut stale, fresh): (Vec<usize>, Vec<usize>) =
        cand.iter().copied().partition(|&i| now.saturating_sub(used[i]) >= grace);
    stale.extend(fresh);
    stale
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(t: u64, n: usize, slots: u64, pages: Vec<usize>) -> VictimInput {
        VictimInput {
            thinnable: t,
            n_drop: n,
            slots,
            pages,
            trim_cut: None,
            trim_pages: Vec::new(),
            trim_slots: 0,
        }
    }

    #[test]
    fn plan_thins_first_when_thinning_reaches_short() {
        // 3 entries, thinnable 100/100/100 (2 checkpoints of 50 B each), short 150
        // -> fully thin the oldest entry, then ONE checkpoint of the next (B3 partial).
        let p = plan_victim_fates(
            &[
                plain(100, 2, 500, vec![]),
                plain(100, 2, 500, vec![]),
                plain(100, 2, 500, vec![]),
            ],
            50,
            &|_| Some((1, 0)),
            150,
        )
        .unwrap();
        assert_eq!(p.thin, vec![(0, 2), (1, 1)]);
        assert!(p.evict.is_empty());
    }

    #[test]
    fn plan_thins_partial_entry_when_short_lands_between_checkpoints() {
        // One entry with 4 unprotected checkpoints of 63 MiB each; short needs only
        // 2 -> the planner credits exactly 2, not all 4 (B3 over-thinning fix).
        let p =
            plan_victim_fates(&[plain(252, 4, 500, vec![])], 63, &|_| Some((1, 0)), 126).unwrap();
        assert_eq!(p.thin, vec![(0, 2)]);
    }

    #[test]
    fn plan_shared_page_credits_once_at_last_referrer() {
        // Two entries sharing one page (refs=2): evicting the first frees nothing of it;
        // the second drops refs to 0 and credits it exactly once. short exceeds what the
        // first entry's physical credit alone reaches, so both are evicted — and neither
        // is thinned (#5: their checkpoints die with the entry).
        let pages = [vec![7usize], vec![7, 8]];
        let refs = |id: usize| match id {
            7 => Some((2, 1000)),
            _ => Some((1, 400)),
        };
        let p = plan_victim_fates(
            &[
                plain(300, 3, 500, pages[0].clone()),
                plain(300, 3, 500, pages[1].clone()),
            ],
            100,
            &refs,
            2000,
        )
        .unwrap();
        assert_eq!(p.evict, vec![0, 1]);
        assert!(p.thin.is_empty());
        // e0: slots only (page 7 still held by e1). e1: slots + page 7 (last ref) + page 8.
        assert_eq!(p.evict_freed, 500 + (500 + 1000 + 400));
    }

    #[test]
    fn plan_is_futile_when_physical_freeing_cannot_reach_short() {
        // Logical bytes() would claim 2x1500 (the shared page counted per entry);
        // physically only the last referrer's eviction frees it -> max physical is
        // 500 + 500 + 1000 = 2000.
        let pages = [vec![7usize], vec![7]];
        let refs = |_: usize| Some((2, 1000));
        let mk = || {
            vec![
                plain(0, 0, 500, pages[0].clone()),
                plain(0, 0, 500, pages[1].clone()),
            ]
        };
        // Exactly reachable: evict both.
        let p = plan_victim_fates(&mk(), 1, &refs, 2000).unwrap();
        assert_eq!(p.evict, vec![0, 1]);
        // One byte beyond: futile — nothing destroyed (R3's guarantee).
        assert!(plan_victim_fates(&mk(), 1, &refs, 2001).is_none());
    }

    #[test]
    fn plan_walk_stops_at_first_crossing() {
        // e0 alone reaches short physically -> evict only it; the walk must not continue.
        let p = plan_victim_fates(
            &[plain(0, 0, 2000, vec![]), plain(0, 0, 500, vec![])],
            1,
            &|_| Some((1, 0)),
            1500,
        )
        .unwrap();
        assert_eq!(p.evict, vec![0]);
        assert_eq!(p.evict_freed, 2000);
    }

    #[test]
    fn plan_trims_when_feasible_and_evicts_when_not() {
        // Page 1: refs=1, 50 B. c0 trimmable (trim = 1 slot of 100 + tail page = 150;
        // evict = slots 200 + page = 250); c1 eviction-only (slots 100).
        let mk = || {
            vec![
                VictimInput {
                    thinnable: 0,
                    n_drop: 0,
                    slots: 200,
                    pages: vec![1],
                    trim_cut: Some(4096),
                    trim_pages: vec![1],
                    trim_slots: 1,
                },
                plain(0, 0, 100, vec![]),
            ]
        };
        let refs = |_: usize| Some((1, 50));
        // short 200: trimming c0 (150) + the optimistic remainder (c1's ceiling 100)
        // covers -> trim c0, then evict c1 for the crossing.
        let p = plan_victim_fates(&mk(), 100, &refs, 200).unwrap();
        assert_eq!(p.trim, vec![(0, 4096)]);
        assert_eq!(p.evict, vec![1]);
        assert_eq!(p.trim_freed, 150);
        assert_eq!(p.evict_freed, 100);
        // short 300: trim c0 (150) + remainder ceiling (100) = 250 < 300 -> trimming
        // would doom the rescue; evict c0 instead.
        let p = plan_victim_fates(&mk(), 100, &refs, 300).unwrap();
        assert!(p.trim.is_empty());
        assert_eq!(p.evict, vec![0, 1]);
    }

    #[test]
    fn plan_shared_page_credits_once_across_trim_and_evict() {
        // Page 8 is in c0's trim TAIL and c1's retained prefix (refs=2). c0's trim drops
        // its ref to 1 — no credit; c1's eviction drops it to 0 and credits it once.
        let c0 = VictimInput {
            thinnable: 0,
            n_drop: 0,
            slots: 100,
            pages: vec![8],
            trim_cut: Some(2048),
            trim_pages: vec![8],
            trim_slots: 1,
        };
        let c1 = plain(0, 0, 100, vec![8]);
        let refs = |_: usize| Some((2, 600));
        // short 300: trim c0 (1 slot * 100; page 8 still held by c1 -> no credit),
        // then evict c1 (slots + the last ref of page 8).
        let p = plan_victim_fates(&[c0, c1], 100, &refs, 300).unwrap();
        assert_eq!(p.trim, vec![(0, 2048)]);
        assert_eq!(p.evict, vec![1]);
        assert_eq!(p.trim_freed, 100);
        assert_eq!(p.evict_freed, 700);
    }

    #[test]
    fn plan_is_futile_when_trims_and_evicts_together_fall_short() {
        // c0 trimmable (trim frees 150, evict 250), c1 eviction-only (100).
        let mk = || {
            vec![
                VictimInput {
                    thinnable: 0,
                    n_drop: 0,
                    slots: 200,
                    pages: vec![1],
                    trim_cut: Some(4096),
                    trim_pages: vec![1],
                    trim_slots: 1,
                },
                plain(0, 0, 100, vec![]),
            ]
        };
        let refs = |_: usize| Some((1, 50));
        // Exactly reachable: trim c0 (150) then evict c1 (100).
        let p = plan_victim_fates(&mk(), 100, &refs, 250).unwrap();
        assert_eq!(p.trim, vec![(0, 4096)]);
        assert_eq!(p.evict, vec![1]);
        // One byte beyond the physical maximum (evict both: 250 + 100): futile.
        assert!(plan_victim_fates(&mk(), 100, &refs, 351).is_none());
    }

    #[test]
    fn grace_order_deprioritizes_fresh_and_never_exempts() {
        // Retention order [0,1,2]; stamps vs now=5, grace=4: entry1 stale (5-0>=4), 0 and 2 fresh.
        let used = [4u64, 0, 3];
        assert_eq!(grace_order(&[0, 1, 2], &used, 5, 4), vec![1, 0, 2]);
        // grace=0 disables: pure retention order.
        assert_eq!(grace_order(&[0, 1, 2], &used, 5, 0), vec![0, 1, 2]);
        // All fresh: order preserved (deprioritization is not exemption).
        let all = [5u64, 5, 5];
        assert_eq!(grace_order(&[0, 1, 2], &all, 5, 4), vec![0, 1, 2]);
    }
}
