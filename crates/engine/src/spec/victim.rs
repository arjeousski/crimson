//! XT85: park victim retry — when the host cap refuses a live sequence's park, free
//! cold shelf data so the current session takes precedence instead. Escalation: thin
//! interior checkpoints, then trim suffixes back to boundary checkpoints, then evict
//! whole entries (the pure fate planner lives in [`super::victim_plan`]). Gated by
//! `MOE_PARK_VICTIM_RETRY=1` in the refusal path of [`super::session`]; default off
//! (refusals behave as before).

use super::prefix_plan::{prefix_park_fallback_on, prefix_park_target};
use super::session::Shelved;
use super::victim_plan::{VictimInput, grace_order, plan_victim_fates};
use super::*;
use crate::decode::PAGE_CELLS;

/// XT85-grace (`MOE_PARK_GRACE=<ticks>`): soft recency protection for the victim retry —
/// entries parked within this many live-request clock ticks of the newest stamp go to the
/// back of victim order (never exempt; see [`super::victim_plan::grace_order`]). Default 0 =
/// off (pure retention order). The session clock advances once per live-sequence request, so
/// ticks approximate requests-since-park.
fn park_grace_ticks() -> u64 {
    static G: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *G.get_or_init(|| {
        std::env::var("MOE_PARK_GRACE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// XT85-spread (`MOE_THIN_SPREAD=1`): drop thinned checkpoints evenly across the session
/// instead of clustering in the dense recent tail, so trim cut points exist at every depth.
/// Default off (min-gap rule). See [`shelf::checkpoint_victims_spread`].
fn thin_spread_on() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        matches!(
            std::env::var("MOE_THIN_SPREAD").as_deref(),
            Ok("1") | Ok("true") | Ok("on")
        )
    })
}
impl Session {
    /// XT85 (`MOE_PARK_VICTIM_RETRY=1`): free cold shelf data so a live sequence
    /// refused at the host cap takes precedence instead of being lost. Victims are
    /// shelved entries only — least valuable first (the same `retention` policy
    /// shelf.rs::victims applies at normal park time), the returning sequence (`keep`)
    /// exempt. XT85-#2/#5 + XT85-trim: fates are planned up front with PHYSICAL
    /// accounting (see [`super::victim_plan::plan_victim_fates`]) — thin unprotected
    /// checkpoints first (preserving KV resumability), then trim a suffix back to its
    /// largest protected checkpoint (the entry stays resumable at it and everything
    /// before), then evict whole entries only when neither reaches the shortfall. An
    /// eviction is credited with its slot buffers plus only those pages whose refs drop
    /// to 0 (shared pages free nothing while another referrer lives; the seq Vec is
    /// plain host malloc the ledger never tracked), and an entry the eviction walk will
    /// remove is never thinned. Returns the planned physical freed bytes: below `short`
    /// (or zero when planning found the rescue futile) the caller's gate keeps the
    /// original refusal — under-crediting is therefore safe, and over-freeing stays
    /// bounded to one entry past the goal.
    pub(super) fn free_victims(
        &mut self,
        dec: &mut Decoder,
        st: &mut Stats,
        short: u64,
        keep: Option<u64>,
    ) -> u64 {
        // Candidates in least-valuable order (retention value, ties to the older entry —
        // the policy shelf.rs::victims applies at normal park time), exempt entries excluded.
        // Lazy-park invariant 2: a resident entry's planes are its only copy — never
        // thin, trim or evict it; if that makes room impossible, the refusal stands.
        let mut cand: Vec<usize> = (0..self.shelf.len()).collect();
        cand.retain(|&i| !self.shelf[i].p.resident() && Some(self.shelf[i].used) != keep);
        let now = self.shelf.iter().map(|s| s.used).max().unwrap_or(0);
        cand.sort_by_key(|&i| {
            shelf::retention(self.shelf[i].seq.len() as u32, self.shelf[i].used, now)
        });

        // XT85-grace: soft recency deprioritization (default off; MOE_PARK_GRACE=<ticks>).
        let grace = park_grace_ticks();
        if grace > 0 {
            let used: Vec<u64> = self.shelf.iter().map(|s| s.used).collect();
            cand = grace_order(&cand, &used, now, grace);
        }
        // Per-candidate planning inputs (in candidate order). Slot bytes = Parked::bytes()
        // - page_bytes (the private `slots` vec's buffer sizes); thinnable = unprotected
        // ckpts. XT85-trim: the largest protected checkpoint below an entry's length is
        // its suffix floor — trimming back to it keeps every header/system-prompt resume
        // point. Handed entries are not trimmable (their host blocks are the shelf-
        // exclusive spare set).
        let slot = dec.checkpoint_bytes();
        let mut cands: Vec<VictimInput> = Vec::with_capacity(cand.len());
        for &i in &cand {
            let e = &self.shelf[i];
            let protected = e.marks.keep_lens(e.seq.len());
            let n =
                e.p.checkpoints()
                    .iter()
                    .filter(|l| !protected.contains(l))
                    .count();
            let (trim_cut, trim_pages, trim_slots) = if e.p.handed() {
                (None, Vec::new(), 0)
            } else {
                match e
                    .p
                    .checkpoints()
                    .into_iter()
                    .filter(|&l| l > 0 && l < e.p.len() && protected.contains(&l))
                    .max()
                {
                    None => (None, Vec::new(), 0),
                    Some(cut) => {
                        let keep_pages = (cut as usize)
                            .div_ceil(PAGE_CELLS as usize)
                            .min(e.p.pages.len());
                        (
                            Some(cut),
                            e.p.pages[keep_pages..].to_vec(),
                            e.p.checkpoints().iter().filter(|&&l| l > cut).count(),
                        )
                    }
                }
            };
            cands.push(VictimInput {
                thinnable: slot * n as u64,
                n_drop: n,
                slots: e.p.bytes().saturating_sub(e.p.page_bytes),
                pages: e.p.pages.clone(),
                trim_cut,
                trim_pages,
                trim_slots,
            });
        }
        let Some(plan) = plan_victim_fates(&cands, slot, &|id: usize| dec.page_ref_size(id), short)
        else {
            // XT85-R3 (generalized to physical accounting): even evicting everything
            // cannot reach the shortfall — freeing would destroy cold data for a
            // refusal that stands either way.
            eprintln!(
                "shelf: victim retry skipped — freeable below short {short} B (futile; refusal stands)"
            );
            // XT85-prefix shadow measurement: at a futile refusal, report the checkpoint
            // prefix a fallback park would have kept instead of losing the sequence whole.
            // Execution wiring lands separately; this quantifies what each loss costs and is
            // gated so normal serving (gate off) never logs or pays for it.
            if prefix_park_fallback_on() {
                let full = self.fed as u32;
                if full > 0 {
                    let payload = dec.park_payload(full);
                    let cps = dec.checkpoints();
                    let per_token = payload / u64::from(full);
                    // available ~= the refusal's free host bytes: total need (payload + end
                    // checkpoint slot) less the shortfall. Log-only estimate — park_with runs
                    // the real cap check once execution is wired.
                    let available = payload.saturating_add(slot).saturating_sub(short);
                    let prefix = prefix_park_target(full, &cps, per_token, slot, available);
                    eprintln!(
                        "shelf: prefix-park fallback would keep {prefix:?} of {full} tok (short {short} B)"
                    );
                }
            }

            return 0;
        };
        let mut freed = 0u64;
        // Phase 1 — thin the planned entries (no removals; shelf indices stay valid).
        // Each entry drops exactly the count the planner credited: all of its
        // unprotected checkpoints when fully thinned, otherwise only the k that
        // `short` needs (arch-park-paging B3 — the old code dropped every
        // unprotected checkpoint of each planned entry even when a fraction reached
        // `short`). Within an entry the least-damaging checkpoints go first
        // (checkpoint_victim's min-gap rule, the same one normal park-time thinning uses).
        for &(pos, k) in &plan.thin {
            let entry = &mut self.shelf[cand[pos]];
            let protected = entry.marks.keep_lens(entry.seq.len());
            let mut avail: Vec<u32> = entry
                .p
                .checkpoints()
                .into_iter()
                .filter(|l| !protected.contains(l))
                .collect();
            if avail.is_empty() {
                continue;
            }
            let drop: Vec<u32> = if k >= avail.len() {
                avail
            } else if thin_spread_on() {
                // XT85-spread: drop evenly across the session, not clustered in the dense tail.
                shelf::checkpoint_victims_spread(&avail, k)
            } else {
                let mut drop = Vec::with_capacity(k);
                while drop.len() < k {
                    let Some(j) = shelf::checkpoint_victim(&avail, |_| false) else {
                        break;
                    };
                    drop.push(avail.remove(j));
                }
                drop
            };
            freed += slot * drop.len() as u64;
            dec.park_thin(&mut entry.p, &drop);
            // XT85-trim parity: physically release the dropped slot buffers. `park_thin`
            // leaves them resident in `slot_free` (`trim_free_slots` only frees past
            // CKPT_SLOTS), so a thin-only rescue would otherwise over-credit and the retry
            // park would still find no room (cache_room reclaims only what its own check needs).
            dec.release_free_slots(drop.len());
            st.thinned += drop.len();
        }
        // Phase 2 — trim suffixes back to the boundary checkpoint (XT85-trim): the entry
        // stays on the shelf, resumable at the cut.
        for &(pos, cut) in &plan.trim {
            self.trim_entry(dec, st, cand[pos], cut);
        }
        // Phase 3 — evict the planned entries, descending shelf index so each removal
        // leaves the lower ones valid (eviction_removal_order).
        let gone: Vec<usize> = plan.evict.iter().map(|&pos| cand[pos]).collect();
        for i in eviction_removal_order(&gone) {
            self.evict(dec, st, i, "victim_retry");
        }
        freed += plan.trim_freed + plan.evict_freed;
        if freed > 0 {
            eprintln!(
                "shelf: victim retry freed ~{freed} B (short {short} B) for the live sequence, shelf {} seqs",
                self.shelf.len()
            );
        }
        freed
    }

    /// XT85-prefix: host-cache refusal handling. Gate on + a protected-checkpoint prefix fits the
    /// free host bytes => park that prefix instead of losing the sequence whole: `Shelved.seq` stays
    /// full while `Parked.len` is the prefix, so a return resumes at the prefix checkpoint and
    /// re-prefills only the tail (a trim cut in everything but name). Best effort: a refused prefix
    /// park or no fitting checkpoint falls through to the ordinary refusal. Gate off = unchanged.
    /// end_win/end_new pass through from the full-park attempt; GPU verification must confirm them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn park_refusal(
        &mut self,
        dec: &mut Decoder,
        st: &mut Stats,
        fed: u32,
        refusals: u64,
        attempt: ParkAttempt,
        _end_win: bool,
        _end_new: bool,
    ) -> Result<ParkOutcome> {
        let full = fed;
        if prefix_park_fallback_on() && full > 0 && dec.cache_refusals() > refusals {
            let payload = dec.park_payload(full);
            let slot = dec.checkpoint_bytes();
            let need = payload.saturating_add(slot);
            // available ~= the free host bytes at refusal time: total need less its shortfall.
            let available = need.saturating_sub(dec.host_shortfall(need));
            let cps = dec.checkpoints();
            let per_token = payload / u64::from(full);
            if let Some(c) = prefix_park_target(full, &cps, per_token, slot, available) {
                // `c` is already an existing checkpoint in `dec.checkpoints()` with `c < full`.
                // Never call `take_checkpoint` here: `settle(c, ..)` asserts `c == pos0 + n`
                // (`full`), which panics on any proper prefix (live crash: 23292 vs 148479).
                // Force copy on the prefix fallback: `prefix_park_target` estimates
                // per-token copy bytes, not a fresh 2.92 GiB host-plane set (which a
                // prefix above `MOE_PARK_HAND_MIN` would otherwise demand).
                dec.force_copy_park = true;
                let result = dec.park_with(c, &self.seq[..c as usize], |_| Ok(()));
                dec.force_copy_park = false;
                if let Ok(p) = result {
                    let outcome = attempt.record(
                        st,
                        ParkOutcome::Parked,
                        if p.handed() { "handover" } else { "copy" },
                    );
                    self.clock += 1;
                    self.shelf.push(Shelved {
                        seq: self.seq[..fed as usize].to_vec(),
                        spec: self.spec,
                        np: self.np,
                        p,
                        used: self.clock,
                        marks: self.marks.clone(),
                        // Prefix cut is an ordinary checkpoint return, not the live end.
                        end_win: false,
                        end_new: false,
                    });
                    return Ok(outcome);
                }
            }
        }
        let reason = if dec.cache_refusals() > refusals {
            "host_cache_budget"
        } else {
            "host_budget"
        };
        Ok(attempt.record(st, ParkOutcome::Refused, reason))
    }

    /// XT85-trim: cut a shelved entry's suffix back to checkpoint `cut`, releasing the
    /// tail pages and dropping the checkpoints above it. The entry stays resumable at
    /// `cut` (and everything before it) via `unpark_prefix`; a return at the new tail is
    /// now an ordinary checkpoint return, so the park-time end flags are cleared.
    /// Returns the physical bytes freed (pages whose refs drop to 0 + dropped slot
    /// buffers) — the same formula the planner credited.
    pub(super) fn trim_entry(
        &mut self,
        dec: &mut Decoder,
        st: &mut Stats,
        i: usize,
        cut: u32,
    ) -> u64 {
        let s = &mut self.shelf[i];
        debug_assert!(!s.p.handed());
        debug_assert!(cut > 0 && cut < s.p.len());
        let before = s.seq.len();
        // 1. Checkpoint slots above the cut return to the free list.
        let drop: Vec<u32> = s.p.checkpoints().into_iter().filter(|&l| l > cut).collect();
        let slot_freed = dec.checkpoint_bytes() * drop.len() as u64;
        dec.park_thin(&mut s.p, &drop);
        // 2. Pages beyond the last page covering `cut` release one reference each (the
        //    buffers free when the last referrer goes — reclaim_pages). The partial page
        //    containing `cut` stays: its prefix cells are still read on resume.
        let keep_pages = (cut as usize)
            .div_ceil(PAGE_CELLS as usize)
            .min(s.p.pages.len());
        let tail: Vec<usize> = s.p.pages[keep_pages..].to_vec();
        let mut page_freed = 0u64;
        for &id in &tail {
            if let Some((r, bytes)) = dec.page_ref_size(id) {
                if r == 1 {
                    page_freed += bytes;
                }
                s.p.page_bytes = s.p.page_bytes.saturating_sub(bytes);
            }
        }
        dec.release_page_ids(&tail);
        s.p.pages.truncate(keep_pages);
        s.p.set_len(cut);
        // 4. Physically release what was just freed so the bytes are actually available to
        //    the next host allocation: a refcount/free-list drop alone leaves them resident,
        //    and the victim-retry park would still find no room (cache_room's reclaim path
        //    frees only what its own check needs). Mirrors unpark_drop for an evicted entry.
        dec.release_free_slots(drop.len());
        dec.reclaim_pages(page_freed);
        // 3. The sequence and its marks end at the cut; a return at the new tail is an
        //    ordinary checkpoint return (end_win/end_new described the old tail).
        s.seq.truncate(cut as usize);
        s.marks.truncate(cut as usize);
        s.end_win = false;
        s.end_new = false;
        st.trimmed += 1;
        eprintln!(
            "shelf: trim {before} -> {cut} tok (freed ~{} B) reason=victim_retry",
            page_freed + slot_freed
        ); // XT80-style log line
        page_freed + slot_freed
    }
}

/// XT85 regression guard: victim indices are collected in retention order, which is
/// generally NOT index order. Removals must proceed in descending *index* order so each
/// `remove(i)` leaves the lower indices valid — removing in reverse collection order
/// indexed stale positions and panicked in `shelf.rs` evict ("len 3 but the index is 3",
/// 2026-12-16).
fn eviction_removal_order(gone: &[usize]) -> Vec<usize> {
    let mut order = gone.to_vec();
    order.sort_unstable();
    order.reverse();
    order
}

#[cfg(test)]
mod tests {
    #[test]
    fn victim_removal_is_descending_index_never_oob() {
        // Victim shelf-indices collected in retention order — deliberately NOT index
        // order: the exact shape that triggered the crash.
        let gone_used_order = [2usize, 0, 3, 1];

        let order = super::eviction_removal_order(&gone_used_order);
        assert_eq!(
            order,
            vec![3usize, 2, 1, 0],
            "removals must go highest index -> lowest"
        );

        // Simulate the removals against a shelf of that length: no index may ever be >= the
        // remaining length (that is the out-of-bounds condition).
        let mut len = gone_used_order.len();
        for &i in &order {
            assert!(i < len, "stale index {i} >= shelf len {len} (OOB)");
            len -= 1;
        }

        // Counter-check: the pre-fix order (reverse of the collected order) WOULD have gone
        // out of bounds — so this test is meaningful, not vacuous.
        let mut buggy = gone_used_order.to_vec();
        buggy.reverse();
        let mut len2 = gone_used_order.len();
        let mut oob = false;
        for &i in &buggy {
            if i >= len2 {
                oob = true;
                break;
            }
            len2 -= 1;
        }
        assert!(
            oob,
            "pre-fix reverse-collected-order should index OOB (test must be meaningful)"
        );
    }
}
