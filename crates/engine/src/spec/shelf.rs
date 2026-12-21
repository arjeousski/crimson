//! Room on the shelf of parked sequences: the byte budget, thinning, who goes.

use super::*;

/// Sessions below this length keep every checkpoint when parked: they park cheaply
/// (≤ ~1 GiB of checkpoints at 64k) and never cause the budget saturation the
/// per-entry retention cap exists for, so the cap applies to long entries only.
const CKPT_KEEP_EXEMPT_TOK: u32 = 65536;

impl Session {
    /// Set the budget for future parking decisions (default [`Config::PARK_BUDGET`]).
    /// Counts token IDs, checkpoints and packed attention caches, including pooled keys.
    /// The one set of handed-over host blocks is separate. Free host memory is checked
    /// independently before parking.
    pub fn set_park_budget(&mut self, bytes: u64) {
        self.budget = Some(bytes);
    }

    /// XT81: cap the checkpoints retained per parked entry (newest kept, protected
    /// ones always kept). Default [`CKPT_SLOTS`] = no cap beyond the slot limit.
    pub fn set_park_ckpt_keep(&mut self, n: usize) {
        self.ckpt_keep = Some(n);
    }

    /// Compute the entire plan, including the end checkpoint, without changing any sequence.
    pub(super) fn plan_park(
        &self,
        dec: &Decoder,
        limit: usize,
        keep: Option<u64>,
        stays: bool,
        keep_live: &[u32],
        attempt: &mut ParkAttempt,
    ) -> std::result::Result<Plan, &'static str> {
        let len = self.fed as u32;
        let budget = attempt.budget_bytes;
        let slot = dec.checkpoint_bytes();
        attempt.kv_bytes = dec.park_payload(len);
        // Lazy park: the KV stays in the decoder's planes — the shelf is charged
        // token IDs and retained checkpoints only, no page charge. The deferred
        // copy-out charges pages when contention comes.
        let lazy = dec.park_lazy(len);
        // Marginal charge: pages already in the store (token-hash hits) are
        // not new physical bytes; existing entries keep their logical charge.
        let base = if lazy {
            u64::from(len) * 4
        } else {
            attempt
                .kv_bytes
                .saturating_sub(dec.page_hit_bytes(len, &self.seq[..len as usize]))
                + u64::from(len) * 4
        };
        let mut live = dec.checkpoints();
        let count = live.iter().filter(|&&l| l < len).count();
        attempt.checkpoint_bytes = (count + 1).min(CKPT_SLOTS) as u64 * slot;
        attempt.requested_bytes = base + attempt.checkpoint_bytes;
        attempt.minimum_bytes = base + slot;
        let mut replace = None;
        if !live.contains(&len) {
            if live.len() == CKPT_SLOTS {
                let i = checkpoint_victim(&live, |l| keep_live.contains(&l))
                    .ok_or("protected_checkpoints")?;
                replace = Some(live.remove(i));
            }
            live.retain(|&l| l < len);
            live.push(len);
        } else {
            live.retain(|&l| l <= len);
        }
        // XT81: cap retained checkpoints per parked entry (newest kept; protected
        // ones always kept); sessions under 64k keep all of theirs. The charge below
        // uses the retained count, and the dropped oldest checkpoints ride
        // `plan.thin` at commit time.
        let (retained, cap_drop) =
            retained_checkpoints(&live, keep_live, retention_cap(len, self.ckpt_keep));
        let incoming = Candidate::new(
            base + retained.len() as u64 * slot,
            len,
            self.clock + 1,
            // A lazy entry takes no host blocks: it is not a handed one either.
            !lazy && dec.parks_handed(len),
            lazy,
            retained,
            keep_live,
        );
        let shelf: Vec<_> = self
            .shelf
            .iter()
            .map(|s| {
                Candidate::new(
                    s.bytes(),
                    // Honest sequence length for retention(): slots.last() is the last
                    // retained checkpoint, which thinning can leave far below seq.len().
                    s.seq.len() as u32,
                    s.used,
                    s.p.handed(),
                    s.p.resident(),
                    s.p.checkpoints(),
                    &s.marks.keep_lens(s.seq.len()),
                )
            })
            .collect();
        let retained = shelf.iter().find(|c| stays && Some(c.entry.used) == keep);
        attempt.minimum_bytes =
            incoming.minimum(slot).bytes + retained.map_or(0, |c| c.entry.bytes);
        let mut plan = plan(&shelf, &incoming, limit, budget, keep, stays, slot).ok_or(
            if incoming.entry.handed && retained.is_some_and(|c| c.entry.handed) {
                "handover_conflict"
            } else if retained.is_some() && limit < 2 {
                "shelf_count"
            } else {
                "shelf_budget"
            },
        )?;
        if !cap_drop.is_empty() {
            let idx = self.shelf.len();
            match plan.thin.iter_mut().find(|(i, _)| *i == idx) {
                Some((_, drop)) => drop.extend(cap_drop),
                None => plan.thin.push((idx, cap_drop)),
            }
        }
        plan.replace = replace;
        Ok(plan)
    }

    /// The new parked sequence owns its buffers. Apply only the changes it requires.
    pub(super) fn commit_park(
        &mut self,
        dec: &mut Decoder,
        st: &mut Stats,
        p: &mut Parked,
        plan: Plan,
        mut attempt: ParkAttempt,
    ) {
        attempt.thinned = plan.thin.iter().map(|(_, drop)| drop.len()).sum();
        attempt.changed_existing =
            !plan.gone.is_empty() || plan.thin.iter().any(|(i, _)| *i < self.shelf.len());
        let (att_tokens, att_thinned) = (attempt.tokens, attempt.thinned);
        attempt.record(
            st,
            ParkOutcome::Parked,
            if p.resident() {
                "lazy"
            } else if p.handed() {
                "handover"
            } else {
                "copy"
            },
        );
        for (i, drop) in plan.thin {
            st.thinned += drop.len();
            let target = if i == self.shelf.len() {
                &mut *p
            } else {
                &mut self.shelf[i].p
            };
            dec.park_thin(target, &drop);
        }
        let gone_n = plan.gone.len();
        for i in plan.gone.into_iter().rev() {
            let reason = if p.handed() && self.shelf[i].p.handed() {
                "handover"
            } else if plan.count.contains(&i) {
                "shelf_count"
            } else {
                "shelf_budget"
            };
            self.evict(dec, st, i, reason);
        }
        // XT80: shelf-growth trace (accounted bytes; compare against GTT usage to
        // spot unaccounted growth). The incoming sequence joins the shelf next.
        let shelf_bytes: u64 = self.shelf.iter().map(|s| s.bytes()).sum::<u64>() + p.bytes();
        let shared_txt = format!(", shared_pages={}/{}", p.shared_pages, p.pages.len());
        eprintln!(
            "shelf: parked {} tok ({} B, handed={}, resident={}), shelf {} seqs {} B, evicted {} thinned {}{}",
            att_tokens,
            p.bytes(),
            p.handed(),
            p.resident(),
            self.shelf.len() + 1,
            shelf_bytes,
            gone_n,
            att_thinned,
            shared_txt,
        );
    }

    pub(super) fn evict(
        &mut self,
        dec: &mut Decoder,
        st: &mut Stats,
        i: usize,
        reason: &'static str,
    ) {
        let (tokens, bytes, handed) = (
            self.shelf[i].seq.len(),
            self.shelf[i].bytes(),
            self.shelf[i].p.handed(),
        );
        eprintln!("shelf: evict {tokens} tok ({bytes} B, handed={handed}) reason={reason}"); // XT80
        let s = self.shelf.remove(i);
        st.evicted += 1;
        st.cache_events.push(CacheEvent::Evict {
            tokens: s.seq.len(),
            handed: s.p.handed(),
            reason,
        });
        dec.unpark_drop(s.p);
    }

    /// Lazy park: copy out the resident entry at shelf index `i` — its deferred
    /// page work ([`Decoder::copy_out_resident`]) — converting it to an ordinary
    /// paged entry with the full KV charge. On a host refusal nothing changes and
    /// the error propagates; the caller decides the fallback.
    pub(super) fn copy_out_resident_entry(&mut self, dec: &mut Decoder, i: usize) -> Result<()> {
        let (pages, page_bytes, shared_pages) = {
            let s = &self.shelf[i];
            debug_assert!(s.p.resident());
            let len = s.p.len();
            dec.copy_out_resident(len, &s.seq[..len as usize])?
        };
        eprintln!(
            "shelf: lazy copy-out {} tok ({} B of pages, shared_pages={}/{})",
            self.shelf[i].p.len(),
            page_bytes,
            shared_pages,
            pages.len()
        );
        let s = &mut self.shelf[i];
        s.p.set_paged(pages, page_bytes, shared_pages);
        Ok(())
    }

    /// Lazy park: free the decoder's planes for a different sequence — copy out
    /// every resident entry except the one used at `keeping_used`. At most one
    /// resident exists (the planes are singular); the loop is defensive.
    pub(super) fn ensure_planes_free(
        &mut self,
        dec: &mut Decoder,
        keeping_used: Option<u64>,
    ) -> Result<()> {
        while let Some(i) = self
            .shelf
            .iter()
            .position(|s| s.p.resident() && Some(s.used) != keeping_used)
        {
            self.copy_out_resident_entry(dec, i)?;
        }
        Ok(())
    }
}

/// XT81: the newest `cap` checkpoints retained per parked entry, plus the dropped
/// oldest unprotected ones. Protected checkpoints (the `keep` set, which includes
/// the newest/end one) are retained even above the cap.
fn retained_checkpoints(live: &[u32], keep: &[u32], cap: usize) -> (Vec<u32>, Vec<u32>) {
    // XT81: retain the newest `cap` checkpoints plus every protected one, even
    // above the cap (card: protected checkpoints are always kept).
    let window = live.len().saturating_sub(cap);
    let mut retained = Vec::with_capacity(live.len());
    let mut drop = Vec::new();
    for (i, l) in live.iter().enumerate() {
        if i >= window || keep.contains(l) {
            retained.push(*l);
        } else {
            drop.push(*l);
        }
    }
    (retained, drop)
}

/// Retention cap for parking a session of `len` tokens with configured keep `keep`
/// (`None` = [`CKPT_SLOTS`], no cap beyond the slot limit). Sessions below
/// [`CKPT_KEEP_EXEMPT_TOK`] keep every checkpoint: small entries park cheaply and
/// never cause the saturation the per-entry cap exists for.
fn retention_cap(len: u32, keep: Option<usize>) -> usize {
    if len < CKPT_KEEP_EXEMPT_TOK {
        CKPT_SLOTS
    } else {
        keep.unwrap_or(CKPT_SLOTS)
    }
}

/// A slot whose removal joins the two smallest gaps. Always keep the newest.
pub(super) fn checkpoint_victim(l: &[u32], protected: impl Fn(u32) -> bool) -> Option<usize> {
    (0..l.len().saturating_sub(1))
        .filter(|&i| !protected(l[i]))
        .min_by_key(|&i| l[i + 1] - if i == 0 { 0 } else { l[i - 1] })
}

/// XT85-spread: pick `k` checkpoints to drop, evenly spaced across the session's length
/// instead of clustered in the densest region (the min-gap rule above). Generation packs
/// checkpoints densely near the tail, so min-gap thinning concentrates on that recent
/// cluster and leaves old stretches sparse — with no cut points at every depth, effective
/// trimming (cutting a suffix back to a checkpoint at any position) is impaired. Spreading
/// the drops keeps the retained checkpoints roughly uniform so a trim cut exists anywhere.
/// Newest is always kept; `l` must be ascending.
pub(super) fn checkpoint_victims_spread(l: &[u32], k: usize) -> Vec<u32> {
    let n = l.len().saturating_sub(1); // keep the newest
    if k == 0 || n == 0 {
        return Vec::new();
    }
    let k = k.min(n);
    let mut drop: Vec<u32> = (0..k).map(|j| l[(j * n) / k]).collect();
    drop.sort_unstable();
    drop.dedup();
    drop
}

pub(super) struct Plan {
    /// Checkpoint displaced to make the new end checkpoint at the slot limit.
    pub(super) replace: Option<u32>,
    /// Indices into the original shelf. The live sequence follows its last element.
    thin: Vec<(usize, Vec<u32>)>,
    pub(super) gone: Vec<usize>,
    count: Vec<usize>,
}

struct Candidate {
    entry: Entry,
    slots: Vec<u32>,
    keep: Vec<u32>,
}

impl Candidate {
    fn new(
        bytes: u64,
        tokens: u32,
        used: u64,
        handed: bool,
        resident: bool,
        slots: Vec<u32>,
        keep: &[u32],
    ) -> Self {
        Self {
            entry: Entry {
                bytes,
                tokens,
                used,
                handed,
                resident,
            },
            slots,
            keep: keep.to_vec(),
        }
    }

    fn minimum(&self, slot: u64) -> Entry {
        let count = self
            .slots
            .iter()
            .rev()
            .skip(1)
            .filter(|l| !self.keep.contains(l))
            .count();
        Entry {
            bytes: self.entry.bytes - count as u64 * slot,
            ..self.entry
        }
    }
}

/// First select mandatory and LRU victims using the smallest acceptable entries.
/// Then remove only as many equally sized checkpoints as the survivors need.
fn plan(
    shelf: &[Candidate],
    incoming: &Candidate,
    limit: usize,
    budget: u64,
    keep: Option<u64>,
    stays: bool,
    slot: u64,
) -> Option<Plan> {
    let entries: Vec<_> = shelf
        .iter()
        .map(|s| {
            if Some(s.entry.used) == keep {
                s.entry
            } else {
                s.minimum(slot)
            }
        })
        .collect();
    let min = incoming.minimum(slot);
    let gone = victims(&entries, limit, budget, min.bytes, keep, stays, min.handed)?;
    let mut total = incoming.entry.bytes;
    let mut order = Vec::new();
    for (i, s) in shelf.iter().enumerate() {
        if gone.contains(&i) {
            continue;
        }
        if Some(s.entry.used) != keep {
            order.push((i, s));
        } else if !stays {
            continue;
        }
        total += s.entry.bytes;
    }
    order.sort_by_key(|(_, s)| s.entry.used);
    order.push((shelf.len(), incoming));
    let mut thin = Vec::new();
    for (i, s) in order {
        if total <= budget {
            break;
        }
        let mut slots = s.slots.clone();
        let mut drop = Vec::new();
        while total > budget {
            let Some(j) = checkpoint_victim(&slots, |l| s.keep.contains(&l)) else {
                break;
            };
            drop.push(slots.remove(j));
            total -= slot;
        }
        if !drop.is_empty() {
            thin.push((i, drop));
        }
    }
    debug_assert!(total <= budget);
    let count = if gone.is_empty() {
        Vec::new()
    } else {
        victims(
            &entries,
            limit,
            u64::MAX,
            min.bytes,
            keep,
            stays,
            min.handed,
        )?
    };
    Some(Plan {
        count,
        replace: None,
        thin,
        gone,
    })
}

/// A parked sequence as [`victims`] sees it.
#[derive(Clone, Copy)]
pub(super) struct Entry {
    tokens: u32,
    pub(super) bytes: u64,
    pub(super) used: u64,
    pub(super) handed: bool,
    /// Lazy park: the payload is still in the decoder's planes (its only copy) —
    /// never an eviction candidate (invariant 2).
    pub(super) resident: bool,
}

/// Approximate replay work saved per intervening switch. Age eventually outweighs
/// length. A tie goes to the older entry, as it does for equally long conversations.
pub(super) fn retention(tokens: u32, used: u64, now: u64) -> (u64, u64) {
    (
        (u64::from(tokens) << 16) / (now.saturating_sub(used) + 1),
        used,
    )
}

/// The shelf entries (ascending indices) that go so that a sequence of `bytes` (handed over:
/// `handed`) can be parked within `limit` sequences and the byte budget — the least valuable
/// first, never the one used at `keep`, never a resident (lazy-park) entry — or `None` if no
/// choice of them makes room. `stays`: the kept sequence remains on the shelf (otherwise it is
/// about to leave and does not count).
pub(super) fn victims(
    shelf: &[Entry],
    limit: usize,
    budget: u64,
    bytes: u64,
    keep: Option<u64>,
    stays: bool,
    handed: bool,
) -> Option<Vec<usize>> {
    let now = shelf.iter().map(|s| s.used).max().unwrap_or(0);
    let kept = shelf.iter().position(|s| Some(s.used) == keep);
    // a kept sequence that comes back whole leaves the shelf: its bytes are not beside the new one
    // (TODO MA5: counted, two conversations of 47K + 54K tokens passed the budget and one was lost)
    let beside = kept.filter(|_| stays);
    if bytes + beside.map_or(0, |i| shelf[i].bytes) > budget {
        return None;
    }
    let mut gone = Vec::new();
    if handed {
        // One handed-over sequence at most: an older one goes, and its host blocks are the spare
        // ones the decoder goes on with.
        if stays && kept.is_some_and(|i| shelf[i].handed) {
            return None;
        }
        gone.extend((0..shelf.len()).filter(|&i| Some(i) != kept && shelf[i].handed));
    }
    let cap = limit + usize::from(kept.is_some() && !stays);
    loop {
        let left = (0..shelf.len()).filter(|i| !gone.contains(i));
        let held: u64 = (left.clone())
            .filter(|&i| stays || Some(i) != kept)
            .map(|i| shelf[i].bytes)
            .sum();
        if held + bytes <= budget && left.clone().count() < cap {
            break;
        }
        // Lazy-park invariant 2: a resident entry's planes are its only copy —
        // it is never evicted; if excluding it makes room impossible, the refusal
        // stands (its small charge still counts against `held` above).
        let i = left
            .filter(|&i| Some(i) != kept && !shelf[i].resident)
            .min_by_key(|&i| retention(shelf[i].tokens, shelf[i].used, now))?;
        gone.push(i);
    }
    gone.sort_unstable();
    Some(gone)
}

#[cfg(test)]
mod tests;
