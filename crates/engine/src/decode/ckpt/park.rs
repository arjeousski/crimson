//! Parking a sequence: its caches leave the card (or are handed over) and come back.

use super::*;

/// `MOE_PARK_LAZY` parsing ("1"/"true", case-insensitive), cached per process —
/// separated from the [`OnceLock`] so it is unit-testable.
fn lazy_gate_on() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| parse_lazy_gate(std::env::var("MOE_PARK_LAZY").ok().as_deref()))
}

/// Pure gate parsing for `MOE_PARK_LAZY`: on only for "1"/"true" (any case).
fn parse_lazy_gate(value: Option<&str>) -> bool {
    value.is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

impl<'g> Decoder<'g> {
    /// Explicit copy commands for a retained prefix plus the state restore.
    /// Excludes a possible source sync, later ring refills and re-checkpoint.
    pub(crate) fn fork_bytes(&self, len: u32) -> u64 {
        let (cells, pooled) = self.parked_cache_layout(len);
        (2 * cells + pooled) * self.caches.len() as u64 + self.checkpoint_bytes()
    }

    /// Bytes per sequence position that [`Decoder::park`] copies (K/V cells and pooled keys of
    /// all caches — paged shelf copies the full payload for handed parks too).
    pub fn park_bytes_per_token(&self) -> u64 {
        self.caches.len() as u64 * (2 * AttnCache::cell_bytes(self.kv_q8) + 64)
    }

    fn parked_cache_layout(&self, len: u32) -> (u64, u64) {
        (
            u64::from(len) * AttnCache::cell_bytes(self.kv_q8),
            u64::from(len).div_ceil(4) * 256,
        )
    }

    /// Whether [`Decoder::park`] classifies this length as handed (tiered cache, longer than
    /// its ring — TODO T5 lineage): the cells are copied from the host planes into pages and
    /// the planes rotate to spare; the entry keeps the handed classification for shelf
    /// exclusivity. XT82: `MOE_PARK_HAND_MIN` raises the threshold (tokens; default = ring
    /// size, i.e. unchanged), and a session-forced copy (`force_copy_park`, set when another
    /// handed entry is already shelved) always copies (from the ring/host mirror).
    /// `MOE_PARK_NO_HAND=1` disables the classification entirely: the paged shelf copies every
    /// park's payload anyway, so the rotation only duplicates the decoder's host-plane set
    /// (charged against the cache cap), forces `rerecord_all()` on park, and arms the
    /// one-handed shelf rules; with it off, every park is a plain copy.
    pub fn parks_handed(&self, len: u32) -> bool {
        fn hand_off() -> bool {
            static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *F.get_or_init(|| {
                std::env::var("MOE_PARK_NO_HAND")
                    .ok()
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            })
        }
        if hand_off() {
            return false;
        }
        fn hand_min() -> u32 {
            static F: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            *F.get_or_init(|| {
                std::env::var("MOE_PARK_HAND_MIN")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0)
            })
        }
        self.kv_hot < self.ctx && !self.force_copy_park && len > self.kv_hot.max(hand_min())
    }

    /// Lazy park (`MOE_PARK_LAZY=1`, default off): park sequences of at least the
    /// ring size without copying — the KV payload stays in the decoder's planes
    /// (GPU caches + host mirrors) as the sole copy, and the page snapshot is
    /// taken lazily when another session needs the planes
    /// ([`Decoder::copy_out_resident`]). Resuming the resident sequence at its
    /// full length continues in place with no copy ([`Decoder::unpark_resident`]).
    /// Mirrors [`Self::parks_handed`]'s gate and works independently of the handed
    /// classification; a session-forced copy (`force_copy_park`, incl. the
    /// prefix-park fallback) is never lazy. Below the ring, parks are paged as
    /// before (the payload fits the card's planes anyway).
    pub fn park_lazy(&self, len: u32) -> bool {
        lazy_gate_on() && len >= self.kv_hot && !self.force_copy_park
    }

    /// Payload bytes a paged park of `len` cells occupies (all caches).
    pub(crate) fn park_payload(&self, len: u32) -> u64 {
        let (cells, pooled) = self.parked_cache_layout(len);
        (2 * cells + pooled) * self.caches.len() as u64
    }

    /// Copies everything the decoder holds of the first `len` positions into host memory (TODO 7.6): the
    /// K/V cells and pooled indexer keys of every attention cache (trunk and MTP, 12.7 KB per position
    /// with Q8_0 cells) — and hands over the checkpoints up to `len`, which carry the rest (recurrent
    /// state, raw-key rings). The decoder keeps its state but has no checkpoints afterwards. A parked
    /// sequence can be resumed at any of its checkpoints, so take one at `len` first if its end matters.
    /// Fails with `OutOfBudget` when host memory is short; nothing is changed then.
    ///
    /// The payload lands in paged-shelf pages from a shared pool (the only
    /// format). A sequence longer than the ring (`parks_handed`) additionally
    /// gives up the decoder's host blocks: after the copy they rotate to the
    /// spare set and the decoder goes on with spare or fresh blocks
    /// (`OutOfBudget` as above), keeping of the sequence what the ring holds:
    /// go on with [`Decoder::restore_from`], [`Decoder::reset`] or [`Decoder::unpark`].
    pub fn park(&mut self, len: u32, seq: &[u32]) -> Result<Parked> {
        self.park_with(len, seq, |_| Ok(()))
    }

    /// Reserve the destination before taking the end checkpoint. `seq` is
    /// the token sequence being parked (page identity for dedup).
    pub(crate) fn park_with(
        &mut self,
        len: u32,
        seq: &[u32],
        checkpoint: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<Parked> {
        assert!(len > 0 && seq.len() >= len as usize);
        // Lazy park: no page planning, charge or copy — the payload stays in the
        // decoder's planes (the sole copy) until contention copies it out.
        if self.park_lazy(len) {
            return self.park_resident(len, seq, checkpoint);
        }
        let c = self.cache_layout();
        let handed = self.parks_handed(len);
        let fresh = handed && self.host_spare.is_empty();
        let n = self.caches.len();
        let (cells, pooled) = self.parked_cache_layout(len);
        let block = if fresh {
            AttnCache::host_bytes(self.ctx, self.kv_q8)
        } else {
            0
        };
        let using_spare = handed && !fresh;
        // Plan against the store index first: hash-hit pages need no new
        // charge and no copy (byte-verified at fill time).
        let mut plans = self.plan_pages(len, seq);
        let hit_bytes: u64 = plans
            .iter()
            .map(|p| match p {
                pages::PagePlan::Hit(id) => self.page_store[*id]
                    .bufs
                    .iter()
                    .map(|b| b.size)
                    .sum::<u64>(),
                _ => 0,
            })
            .sum();
        // Page buffers already in the store (hits and reusable free entries)
        // need no new charge; the exact cap is enforced per allocation.
        // A fresh host-block set is charged when the decoder needs new planes
        // after a handed park.
        let need = ((2 * cells + pooled) * n as u64)
            .saturating_sub(hit_bytes)
            .saturating_sub(self.page_free_bytes())
            + block * n as u64;
        self.cache_room(need, self.park_keep, using_spare)?;
        // Reserve the page entries before the checkpoint.
        let mut page_ids = self.take_pages(len, seq, &mut plans)?;
        // Keep the promised spare out of the free pool during the end checkpoint.
        let mut set = if using_spare {
            std::mem::take(&mut self.host_spare)
        } else {
            Vec::new()
        };
        let result = (|| {
            if fresh {
                for _ in 0..n {
                    set.push(self.cache_buffer(block)?);
                }
            }
            checkpoint(self)?;
            // A complete ring copies directly; a cut after wrap or an
            // incomplete MTP ring still needs the mirror.
            let via_host = c.tiered() && !self.ring_covers(len);
            if via_host {
                self.tier_sync(len)?;
            }
            self.fill_pages(&mut page_ids, &mut plans, len, seq, via_host)
        })();
        if let Err(e) = result {
            if using_spare {
                self.host_spare = std::mem::take(&mut set);
            } else {
                for b in set {
                    self.free_cache(b);
                }
            }
            self.release_page_ids(&page_ids);
            return Err(e);
        }
        if handed {
            self.tier_handed();
            let old = self.hosts_swap(set);
            if self.host_spare.is_empty() {
                self.host_spare = old;
            } else {
                for b in old {
                    self.free_cache(b);
                }
            }
        }
        self.checkpoint_trim(len, false);
        let page_bytes: u64 = page_ids
            .iter()
            .map(|&id| self.page_store[id].bufs.iter().map(|b| b.size).sum::<u64>())
            .sum();
        let shared_pages = plans
            .iter()
            .filter(|p| matches!(p, pages::PagePlan::Hit(_)))
            .count() as u32;
        let p = Parked {
            len,
            handed,
            resident: false,
            slots: std::mem::take(&mut self.slots),
            pages: page_ids,
            page_bytes,
            shared_pages,
        };
        if handed && let Err(e) = self.rerecord_all() {
            self.unpark_drop(p);
            return Err(e);
        }
        Ok(p)
    }

    /// Lazy park: the resident half of [`Self::park_with`] — the end checkpoint
    /// and the slot hand-over happen exactly as in a paged park, but no pages are
    /// planned, charged or filled: the payload stays in the decoder's planes as
    /// the sole copy. The entry must be copied out ([`Self::copy_out_resident`])
    /// before anything else writes the planes for another sequence. A refused end
    /// checkpoint changes nothing (the slots stay with the decoder).
    fn park_resident(
        &mut self,
        len: u32,
        seq: &[u32],
        checkpoint: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<Parked> {
        debug_assert!(seq.len() >= len as usize);
        checkpoint(self)?;
        self.checkpoint_trim(len, false);
        Ok(Parked {
            len,
            handed: false,
            resident: true,
            slots: std::mem::take(&mut self.slots),
            pages: vec![],
            page_bytes: 0,
            shared_pages: 0,
        })
    }

    /// Lazy park: the deferred page work of a resident entry — plan, allocate and
    /// fill the pages for an already-resident sequence whose cells are still in
    /// the decoder's planes. Checkpoints are NOT re-taken (they rode along at
    /// park time) and no host blocks rotate (a lazy park never gave any up).
    /// On error nothing changes and the entry stays resident.
    pub(crate) fn copy_out_resident(
        &mut self,
        len: u32,
        seq: &[u32],
    ) -> Result<(Vec<usize>, u64, u32)> {
        assert!(len > 0 && seq.len() >= len as usize);
        let c = self.cache_layout();
        let n = self.caches.len();
        let (cells, pooled) = self.parked_cache_layout(len);
        // Plan against the store index first: hash-hit pages need no new charge.
        let mut plans = self.plan_pages(len, seq);
        let hit_bytes: u64 = plans
            .iter()
            .map(|p| match p {
                pages::PagePlan::Hit(id) => self.page_store[*id]
                    .bufs
                    .iter()
                    .map(|b| b.size)
                    .sum::<u64>(),
                _ => 0,
            })
            .sum();
        // Hash-hit pages need no new charge. Do not subtract page_free_bytes()
        // here: cache_room() reclaims free pages itself when short > 0, and
        // subtracting them hides the real shortfall until store_new_entry fails
        // one buffer at a time.
        let need = ((2 * cells + pooled) * n as u64).saturating_sub(hit_bytes);
        self.cache_room(need, self.park_keep, false)?;
        let mut page_ids = self.take_pages(len, seq, &mut plans)?;
        // The same mirror decision a paged park of this length would make.
        let via_host = c.tiered() && !self.ring_covers(len);
        let result = (|| {
            if via_host {
                self.tier_sync(len)?;
            }
            self.fill_pages(&mut page_ids, &mut plans, len, seq, via_host)
        })();
        if let Err(e) = result {
            self.release_page_ids(&page_ids);
            return Err(e);
        }
        let page_bytes: u64 = page_ids
            .iter()
            .map(|&id| self.page_store[id].bufs.iter().map(|b| b.size).sum::<u64>())
            .sum();
        let shared_pages = plans
            .iter()
            .filter(|p| matches!(p, pages::PagePlan::Hit(_)))
            .count() as u32;
        Ok((page_ids, page_bytes, shared_pages))
    }

    /// Puts a parked sequence back in place of the current one, whose checkpoints are dropped. The
    /// decoder then stands nowhere: [`Decoder::restore`] one of the parked checkpoints next.
    pub fn unpark(&mut self, p: Parked) -> Result<()> {
        let len = p.len;
        self.unpark_prefix(p, len)
    }

    pub(crate) fn unpark_prefix(&mut self, p: Parked, len: u32) -> Result<()> {
        assert!(len > 0 && len <= p.len);
        let r = self.restore_pages(&p, len);
        self.unparked(p, len, r)
    }

    /// Lazy park: bring a resident entry back without any copy — the decoder's
    /// planes provably still hold its cells (nothing was written for another
    /// sequence since the park). Same state transitions as
    /// [`Self::unpark_prefix`]; the page restore is skipped and there are no
    /// pages to release.
    pub(crate) fn unpark_resident(&mut self, p: Parked, len: u32) -> Result<()> {
        assert!(len > 0 && len <= p.len);
        debug_assert!(p.resident());
        self.unparked(p, len, Ok(()))
    }

    /// Brings the first `len` positions of a parked sequence back and leaves `p` as it is: for a
    /// request that shares only a prefix with it, so that the rest of the parked sequence can
    /// still be resumed later. `len` must be one of `p`'s checkpoints; the decoder stands there
    /// afterwards (as after [`Decoder::unpark`] + [`Decoder::restore`]) and has no checkpoints of
    /// its own.
    pub(crate) fn unpark_copy(&mut self, p: &Parked, len: u32, us: Option<&mut f64>) -> Result<()> {
        assert!(len > 0 && len <= p.len);
        let s = (p.slots.iter())
            .find(|s| s.len == len)
            .expect("no checkpoint at this length");
        let r = self.restore_pages(p, len);
        // the decoder's own checkpoints belong to the sequence that was replaced
        self.checkpoint_trim(0, true);
        self.commit = 0;
        self.step_first = None;
        self.awaiting = 0;
        self.h_src = HSrc::Lost;
        r?;
        Self::restore_slot_span(self.gpu, &self.ckpt_parts(), s, us)?;
        self.h_src = s.h_src;
        self.mtp_pos = s.mtp_pos;
        Ok(())
    }

    /// Test hook: host memory that parking leaves free (default [`HOST_KEEP`]); a value above
    /// the machine's memory makes every park fail with `OutOfBudget`.
    #[doc(hidden)]
    pub fn set_park_keep(&mut self, bytes: u64) {
        self.park_keep = bytes;
    }

    /// The end of [`Decoder::unpark`]: `r` = how its copies went.
    fn unparked(&mut self, p: Parked, len: u32, r: Result<()>) -> Result<()> {
        self.checkpoint_trim(0, true);
        self.commit = 0;
        self.step_first = None;
        self.awaiting = 0;
        self.h_src = HSrc::Lost;
        self.release_page_ids(&p.pages);
        self.slots = p.slots;
        // A failed copy can leave a mixture of the two sequences in VRAM.
        self.checkpoint_trim(if r.is_ok() { len } else { 0 }, r.is_err());
        self.trim_free_slots();
        r
    }

    /// Releases the memory of a parked sequence that will not come back:
    /// its pages return to the pool, its checkpoint buffers to the free list.
    pub fn unpark_drop(&mut self, p: Parked) {
        self.release_page_ids(&p.pages);
        self.slot_free.extend(p.slots.into_iter().map(|s| s.buf));
        self.trim_free_slots();
    }

    pub(in crate::decode) fn trim_free_slots(&mut self) {
        while self.slot_free.len() + self.slots.len() > CKPT_SLOTS {
            let b = self.slot_free.pop().unwrap();
            self.free_cache(b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::parse_lazy_gate;

    #[test]
    fn lazy_gate_parsing() {
        // MOE_PARK_LAZY: on only for "1"/"true" (any case); unset and everything
        // else off — gate OFF must be an exact no-op.
        assert!(parse_lazy_gate(Some("1")));
        assert!(parse_lazy_gate(Some("true")));
        assert!(parse_lazy_gate(Some("TRUE")));
        assert!(parse_lazy_gate(Some("True")));
        assert!(!parse_lazy_gate(None));
        assert!(!parse_lazy_gate(Some("")));
        assert!(!parse_lazy_gate(Some("0")));
        assert!(!parse_lazy_gate(Some("false")));
        assert!(!parse_lazy_gate(Some("yes")));
        assert!(!parse_lazy_gate(Some("2")));
    }
}
