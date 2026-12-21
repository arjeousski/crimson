//! What the decoder holds between requests: the live sequence, its checkpoints, parked sequences.

use super::*;
mod reservations;
mod snapshot;
pub(super) use reservations::checkpoint_ahead;
use reservations::replaced;

/// What the decoder still holds from the last requests (TODO 7.0 / 7.6): give the same one to every
/// [`generate_in`] call on a decoder and a request whose prompt starts like an earlier one only decodes
/// the rest.
///
/// A request resumes from the end of the last sequence (prompt + produced tokens) when its prompt
/// contains all of it, otherwise from the latest of the decoder's checkpoints inside the common prefix.
/// Checkpoints are taken at the end of every prompt (all but its final token), every
/// [`Config::ckpt_every`] prompt tokens and every [`Config::ckpt_gen`] produced tokens. They matter
/// because the recurrent state (GDN, conv windows, PLE history) cannot be cut back, and the normal next
/// request does leave the old sequence early: the chat template re-renders an assistant turn with its
/// thinking and content trimmed.
///
/// Besides the live sequence the session keeps up to [`Config::park`] older ones in host memory
/// ([`Decoder::park`]): when a request shares little with the live sequence (another conversation, a
/// sub-agent, a rewritten history) the live one is parked instead of lost, and a request that
/// continues a parked one gets it back for the cost of a copy.
///
/// With a tiered K/V cache (contexts above 131072) a live sequence longer than the ring is copied
/// into paged-shelf pages and gives up the decoder's host blocks (TODO T5, [`Decoder::park`]):
/// after the copy they rotate to the spare set and the decoder goes on with spare or fresh blocks.
/// Such blocks are whole planes (2,992 MiB for the 11 caches at 262144) whatever the sequence's
/// length, so the shelf holds one sequence of this kind at most, outside the byte budget below:
/// the engine then has two sets of host blocks, the decoder's and the spare one's.
#[derive(Default)]
pub struct Session {
    pub(super) private_side: bool,
    pub(super) hint: Option<swarm::Hint>,
    /// The next generation continues the last one ([`Session::continue_swarm`]).
    pub(super) continued: bool,
    /// Every token of the last sequence with a known id.
    pub(super) seq: Vec<u32>,
    /// The decoder holds the state of `seq[..fed]`.
    pub(super) fed: usize,
    /// The MTP cache was kept in step (speculation on).
    pub(super) spec: bool,
    /// Length of the last prompt.
    pub(super) np: usize,
    pub(super) shelf: Vec<Shelved>,
    pub(super) budget: Option<u64>,
    /// XT81: checkpoints retained per parked entry (`None` = [`CKPT_SLOTS`]).
    pub(super) ckpt_keep: Option<usize>,
    pub(super) clock: u64,
    pub(super) marks: Marks,
    /// Incoming request metadata is independent of the seat chosen during routing.
    pub(super) next: header::Incoming,
    /// The suffix index of the last prompt (TODO DC11), for the next request to extend.
    pub(super) index: Option<suffix::SuffixIndex>,
    /// The other resident sequences of the decoder (TODO MA2, `route.rs`), by the decoder's index
    /// (`None` at the live one's); empty = the decoder's one sequence is all there is.
    pub(super) away: Vec<Option<route::Away>>,
    /// When the live sequence last took a request (`clock`).
    pub(super) used: u64,
    /// The resident sequence occupied by [`Gen::start_beside`].
    pub(super) pinned: Option<usize>,
}

/// Checkpoint protection belongs to a conversation, including while it is parked.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Marks {
    pub(super) lease: Option<swarm::Lease>,
    /// Ends of the last two distinct prompts.
    pins: Vec<usize>,
    /// System and tool boundaries in that conversation.
    headers: Vec<usize>,
    /// Actual batched prefill ranges. Gaps used step arithmetic, including
    /// generated tokens that later became part of the prompt.
    pub(super) chunks: Vec<std::ops::Range<usize>>,
    pub(super) side: Vec<usize>,
}

impl Marks {
    pub(super) fn keep_lens(&self, end: usize) -> Vec<u32> {
        self.pins
            .iter()
            .chain(&self.headers)
            .chain(&self.side)
            .copied()
            .chain(self.fork_pin())
            .chain([end])
            .filter(|&l| l <= end)
            .map(|l| l as u32)
            .collect()
    }

    /// XT85-trim: a shelved sequence cut back to `end` positions — boundaries beyond
    /// the cut describe checkpoints that no longer exist, so they go. A chunk straddling
    /// the cut keeps its real start and ends at the cut.
    pub(super) fn truncate(&mut self, end: usize) {
        self.pins.retain(|&l| l <= end);
        self.headers.retain(|&l| l <= end);
        self.side.retain(|&l| l <= end);
        self.chunks.retain_mut(|c| {
            if c.start >= end {
                false
            } else {
                c.end = c.end.min(end);
                true
            }
        });
    }
}

/// A sequence in host memory.
pub(super) struct Shelved {
    /// The tokens whose state is parked.
    pub(super) seq: Vec<u32>,
    pub(super) spec: bool,
    /// Length of its last prompt: a request that leaves the sequence before that point is another
    /// branch of the conversation, not its continuation (see [`resume`]).
    pub(super) np: usize,
    pub(super) p: Parked,
    pub(super) used: u64,
    pub(super) marks: Marks,
    /// It stood behind a verify window when it was parked (TODO MA2, [`Decoder::step_first`]).
    pub(super) end_win: bool,
    /// The checkpoint at its end was taken for the park: a sequence that comes back at its end
    /// gives it up again and has the checkpoints it would have had it never left.
    pub(super) end_new: bool,
}

impl Shelved {
    pub(super) fn bytes(&self) -> u64 {
        self.p.bytes() + self.seq.capacity() as u64 * 4
    }
}

/// A parked sequence must reach this much further into the prompt than the live one to be swapped in,
/// and a live sequence must lose this many tokens to be worth parking (a swap costs two copies of
/// 12.7 KB per token; a prefill chunk decodes about 2,400 tokens per second).
pub(super) const SWAP_MIN: usize = 1024;

/// Result of attempting to preserve a live conversation before replacing it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ParkOutcome {
    /// Parking is disabled or the live sequence is too short.
    #[default]
    Skipped,
    /// The shelf or host memory had insufficient room.
    Refused,
    /// The sequence is on the shelf.
    Parked,
}

/// Only an explicit host budget refusal is safe to skip. A failed transfer or
/// command recording can leave the decoder unusable.
fn allow_host_refusal<T>(result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(gpu::Error::OutOfBudget {
            heap: gpu::Heap::Host,
            ..
        }) => Ok(None),
        Err(e) => Err(e),
    }
}

/// XT85 (`MOE_PARK_VICTIM_RETRY=1`): on a host-cache refusal of the live sequence's
/// park, free cold shelf data (thin checkpoints first, then evict whole entries) so
/// the current session takes precedence. Default off: refusals behave exactly as before.
pub(super) fn victim_retry_on() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        matches!(
            std::env::var("MOE_PARK_VICTIM_RETRY").as_deref(),
            Ok("1") | Ok("true") | Ok("on")
        )
    })
}

impl Session {
    /// The checkpoints eviction keeps for a prompt ending at `pin`, and the chunk boundaries.
    /// Strict cold requests cut at headers even with checkpointing disabled.
    pub(super) fn keep(&self, pin: usize, cut_headers: bool) -> (Vec<usize>, Vec<usize>) {
        let hdrs = if cut_headers || !self.marks.side.is_empty() {
            self.marks.headers.clone()
        } else {
            Vec::new()
        };
        let mut k = vec![pin];
        k.extend(&hdrs);
        k.extend(&self.marks.pins);
        k.extend(&self.marks.side);
        k.extend(self.marks.fork_pin());
        (k, hdrs)
    }

    /// The old sequence has supplied its prefix. Keep only the history the new
    /// request actually shares. Explicit incoming boundaries supersede inherited ones.
    pub(super) fn begin_prompt(&mut self, start: usize, next: header::Incoming) {
        self.seq.clear();
        self.fed = 0;
        self.np = 0;
        self.marks.pins.retain(|&l| l <= start);
        self.keep_side(start, next.side);
        self.marks.headers.retain(|&l| l <= start);
        self.marks.chunks.retain(|c| c.end <= start);
        if let Some(h) = next.headers {
            self.marks.headers = h;
        }
    }

    /// Retrying the same turn must not displace the preceding prompt end.
    pub(super) fn pin(&mut self, pin: usize) {
        let pins = &mut self.marks.pins;
        pins.retain(|&p| p != pin);
        pins.push(pin);
        if pins.len() > 2 {
            pins.remove(0);
        }
    }

    /// Forgets the live sequence and its checkpoint protection.
    pub fn clear(&mut self) {
        self.next = header::Incoming::default();
        self.begin_prompt(0, header::Incoming::default());
        self.marks = Marks::default();
    }

    /// Tries to preserve the live sequence before a request with `cache_prompt: false`.
    /// On any successful outcome, call [`Session::clear`] before resetting the decoder.
    /// On error, stop serving and destroy the session and decoder.
    pub fn park_live(&mut self, dec: &mut Decoder, limit: usize) -> Result<ParkOutcome> {
        self.park_live_with_stats(dec, limit, &mut Stats::default())
    }

    /// Like [`Session::park_live`], including the work done before a cold request.
    pub fn park_live_with_stats(
        &mut self,
        dec: &mut Decoder,
        limit: usize,
        st: &mut Stats,
    ) -> Result<ParkOutcome> {
        let start = Instant::now();
        let outcome = self.park_current(dec, st, limit, None, false, None)?;
        st.swap_s += start.elapsed().as_secs_f64();
        Ok(outcome)
    }

    /// The same parking path for a cold reset and for a switch in [`resume`].
    /// `keep` identifies the incoming parked sequence. `resume_at` is the checkpoint
    /// inside the live sequence that the incoming request may still need.
    pub(super) fn park_current(
        &mut self,
        dec: &mut Decoder,
        st: &mut Stats,
        limit: usize,
        keep: Option<u64>,
        stays: bool,
        resume_at: Option<usize>,
    ) -> Result<ParkOutcome> {
        let fed = self.fed as u32;
        let (held, reserve_bytes) = dec.start_park_measurement();
        // XT82 copy-fallback: a second handed park would evict the shelved handed
        // entry (victims' one-handed rule); copy the newcomer instead so both
        // long sessions survive. The returning sequence (`keep`) is exempt: its
        // blocks are the donor either way. Cleared on every exit below.
        let other_handed = self
            .shelf
            .iter()
            .any(|s| s.p.handed() && Some(s.used) != keep);
        dec.force_copy_park = dec.parks_handed(fed) && other_handed;
        let mut was_copy = dec.force_copy_park;
        let mut attempt = ParkAttempt {
            host_before_bytes: held,
            host_after_bytes: held,
            host_peak_bytes: held,
            reserve_bytes,
            slots_used: self.shelf.len(),
            slot_limit: limit,
            tokens: self.fed,
            handed: dec.parks_handed(fed),
            before_bytes: self.parked_bytes(),
            budget_bytes: self.budget.unwrap_or(Config::PARK_BUDGET),
            ..Default::default()
        };
        if limit == 0 || self.fed < SWAP_MIN {
            dec.force_copy_park = false;
            let reason = if limit == 0 { "disabled" } else { "too_short" };
            return Ok(attempt.record(st, ParkOutcome::Skipped, reason));
        }
        // Lazy park: the live sequence's KV would stay in the planes — but a
        // resident entry already owns them (invariant 4: at most one). Two cases:
        // - the kept entry is resident and this request does not stay on it (a
        //   fast-path candidate; the guard in `resume` applies the exact
        //   full-length test — over-forcing a paged park here is always correct):
        //   it keeps the planes and this park must not be lazy, so copy it as
        //   today (one copy total; the resident resumes zero-copy later).
        // - otherwise: copy the resident out first; if that copy is refused, fall
        //   back to a plain paged park so the refusal path below handles the
        //   pressure exactly as today. The fallback stays sticky across a
        //   victim-retry re-plan (`was_copy`).
        let fast_keep = if stays {
            None
        } else {
            keep.filter(|&u| self.shelf.iter().any(|s| s.used == u && s.p.resident()))
        };
        if dec.park_lazy(fed) && self.shelf.iter().any(|s| s.p.resident()) {
            if fast_keep.is_some() {
                dec.force_copy_park = true;
                was_copy = true;
            } else {
                match self.ensure_planes_free(dec, None) {
                    Ok(()) => {}
                    Err(gpu::Error::OutOfBudget { .. }) => {
                        dec.force_copy_park = true;
                        was_copy = true;
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        // A parked sequence resumes at checkpoints only, so give its end one first.
        let mtp_tok = self.spec.then(|| self.seq[self.fed]);
        let end_win = dec.after_window();
        let end_new = dec.checkpoint_at(fed) != Some(fed);
        let mut keep_live = self.marks.keep_lens(self.fed);
        if let Some(r) = resume_at {
            keep_live.push(r as u32);
        }
        let plan = self.plan_park(dec, limit, keep, stays, &keep_live, &mut attempt);
        if let (Some(h), Some(d)) = (&self.hint, &mut st.swarm) {
            let now = Instant::now();
            let live = self.marks.value(h, now);
            // The plan has unique victims. A retained handed source makes
            // another handed park impossible even with an empty shelf.
            d.victim_us = plan.as_ref().map_or(0, |p| {
                p.gone
                    .iter()
                    .map(|&i| self.shelf[i].marks.value(h, now).loss())
                    .sum()
            });
            d.skip = swarm::skip(live, d.victim_us).or_else(|| {
                (d.retain
                    && attempt.handed
                    && self
                        .shelf
                        .iter()
                        .any(|s| Some(s.used) == keep && s.p.handed()))
                .then_some("retain_source")
            });
            // With one seat and two returning long histories, dropping the
            // worker merely moves the miss. Keep the control for that case.
            if self.away.is_empty() && d.skip == Some("cheaper_replay") {
                d.fallback = Some("both_return");
                d.skip = None;
            }
            if !h.shadow
                && let Some(reason) = d.skip
            {
                return Ok(attempt.record(st, ParkOutcome::Skipped, reason));
            }
        }
        let mut plan = match plan {
            Ok(p) => p,
            Err(reason) => {
                dec.force_copy_park = false;
                return Ok(attempt.record(st, ParkOutcome::Refused, reason));
            }
        };
        let refusals = dec.cache_refusals();
        let mut result = dec.park_with(fed, &self.seq[..fed as usize], |dec| {
            take_checkpoint(dec, st, self.fed, mtp_tok, plan.replace)
        });
        attempt.after_allocation(dec, &result);
        dec.force_copy_park = false;
        // XT85-R2: the refusal's own need/free is the true per-allocation shortfall;
        // attempt.requested_bytes is the plan's aggregate logical charge (shelf.rs adds
        // every checkpoint slot beside the payload), inflated against what the host cap
        // actually rejected.
        let refusal_short = match &result {
            Err(gpu::Error::OutOfBudget {
                heap: gpu::Heap::Host,
                need,
                free,
            }) => Some(need.saturating_sub(*free)),
            _ => None,
        };
        let mut p_opt = allow_host_refusal(result)?;
        // XT85: the live sequence always takes precedence. On a host-cache refusal,
        // free cold shelf data (thin checkpoints first, then evict whole entries,
        // oldest first) and retry once. Victim removals make the original plan's
        // indices stale, so recompute it before the retry; if the re-plan fails or
        // the retry is still refused, the outcome is exactly the old refusal.
        if p_opt.is_none() && victim_retry_on() && dec.cache_refusals() > refusals {
            let mut short =
                refusal_short.unwrap_or_else(|| dec.host_shortfall(attempt.requested_bytes));
            // XT85-#2b: the first refusal only prices cache_room's payload `need`;
            // completing the park also allocates the end-checkpoint slot (a separate
            // cap check — skipped only when #4's checkpoint_at(fed) hit applies). Reserve
            // it so the retry frees enough to finish the park, not just clear cache_room.
            if short > 0 && dec.checkpoint_at(fed) != Some(fed) {
                short += dec.checkpoint_bytes();
            }
            if short > 0 && self.free_victims(dec, st, short, keep) >= short {
                // XT85-R1: re-establish XT82's one-handed rule against the post-victim
                // shelf, and never upgrade an attempt-1 forced copy to handed after
                // evicting the old handed entry — `free_victims` sized `short` for a copy,
                // not a fresh 2.92 GiB host-plane set.
                let other_handed = self
                    .shelf
                    .iter()
                    .any(|s| s.p.handed() && Some(s.used) != keep);
                dec.force_copy_park = was_copy || (dec.parks_handed(fed) && other_handed);
                match self.plan_park(dec, limit, keep, stays, &keep_live, &mut attempt) {
                    Ok(plan2) => {
                        plan = plan2;
                        // XT85-#4 (closes R5): attempt 1's end checkpoint survives
                        // park_with's error path and the retry is synchronous — no steps
                        // in between — so a slot already sitting exactly at `fed` is
                        // byte-identical: skip the ~63 MiB D2H re-copy and the st.ckpts
                        // double-count. If attempt 1 refused inside the checkpoint itself,
                        // no slot exists and the take runs as before.
                        result = dec.park_with(fed, &self.seq[..fed as usize], |dec| {
                            if dec.checkpoint_at(fed) != Some(fed) {
                                take_checkpoint(dec, st, self.fed, mtp_tok, plan.replace)?;
                            }
                            Ok(())
                        });
                        dec.force_copy_park = false;
                        // XT85-R4 (accepted, watch logs): a non-Host error here
                        // propagates as a fatal Err — gate-off never takes this path.
                        p_opt = allow_host_refusal(result)?;
                    }
                    Err(reason) => {
                        // Re-plan failed after freeing: the outcome is exactly the old
                        // refusal, but honour the clear-on-every-exit invariant.
                        eprintln!("shelf: victim retry re-plan failed ({reason})");
                        dec.force_copy_park = false;
                    }
                }
            }
        }
        let Some(mut p) = p_opt else {
            return self.park_refusal(dec, st, fed, refusals, attempt, end_win, end_new);
        };
        self.commit_park(dec, st, &mut p, plan, attempt);
        self.clock += 1;
        self.shelf.push(Shelved {
            seq: self.seq[..self.fed].to_vec(),
            spec: self.spec,
            np: self.np,
            p,
            used: self.clock,
            marks: self.marks.clone(),
            end_win,
            end_new,
        });
        Ok(ParkOutcome::Parked)
    }

    /// Releases the parked sequences. Call it before the decoder is destroyed.
    pub fn destroy(mut self, dec: &mut Decoder) {
        for s in self.shelf.drain(..) {
            dec.unpark_drop(s.p);
        }
    }

    /// Number of parked sequences.
    pub fn parked(&self) -> usize {
        self.shelf.len()
    }

    /// Host bytes of the parked sequences, without the host blocks of a handed-over one
    /// ([`Session::parked_host_bytes`]).
    pub fn parked_bytes(&self) -> u64 {
        self.shelf.iter().map(Shelved::bytes).sum()
    }

    /// Bytes of the host blocks that handed-over sequences hold (TODO T5).
    pub fn parked_host_bytes(&self) -> u64 {
        self.shelf.iter().map(|s| s.p.host_bytes()).sum()
    }
}

/// [`Decoder::checkpoint`] with the bookkeeping; a checkpoint that finds no host memory is skipped.
/// When the slots are full, the checkpoint whose loss joins the two smallest neighbouring gaps makes
/// room — but never one in `keep` (the end of this request's prompt, the most likely place for the next
/// request to resume, and since DC9 the ends of the two prompts before and the end of the system
/// message) and never the newest.
pub(super) fn checkpoint(
    dec: &mut Decoder,
    st: &mut Stats,
    len: usize,
    mtp_tok: Option<u32>,
    keep: &[usize],
) -> Result<()> {
    let replace = replaced(dec, len, keep);
    allow_host_refusal(take_checkpoint(dec, st, len, mtp_tok, replace))?;
    Ok(())
}

pub(super) fn take_checkpoint(
    dec: &mut Decoder,
    st: &mut Stats,
    len: usize,
    mtp_tok: Option<u32>,
    replace: Option<u32>,
) -> Result<()> {
    let t = Instant::now();
    let t0 = crate::decode::trace::mono();
    let held = dec.checkpoints().len();
    if let Some(l) = replace {
        dec.checkpoint_drop(l);
    }
    dec.checkpoint(len as u32, mtp_tok)?;
    st.ckpts += 1;
    st.ckpt_s += t.elapsed().as_secs_f64();
    if crate::decode::trace::on() {
        let ms = 1e3 * t.elapsed().as_secs_f64();
        crate::decode::trace::emit("ckpt", t0, &format!("len={len} held={held}"), ms);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
