//! Checkpoints of the sequence state and parking in host memory.

use super::*;
pub(crate) mod pages;
mod ahead;
mod park;
pub(super) use ahead::Saved;
mod snapshot;

/// Checkpoint slots per sequence ([`Decoder::checkpoint`]; 66 MB of host memory each).
pub const CKPT_SLOTS: usize = 48;
/// Upper bound for the active checkpoint tables in a loaded worker. Does
/// not include the shelf or transient copies during a park.
pub fn checkpoint_capacity(seqs: usize) -> u64 {
    let attn = (0..N_LAYER).filter(|&i| is_attn(i)).count();
    let states = (N_LAYER - attn) as u64 * GdnState::BYTES.next_multiple_of(256);
    let slot = states + WIN_BYTES + 8192 * 4 + (attn + 1) as u64 * 8 * 128 * 2;
    seqs as u64 * CKPT_SLOTS as u64 * slot
}

/// Host memory left free by checkpoints, parked sequences and the host blocks of a tiered cache.
pub const HOST_KEEP: u64 = 4 << 30;

/// One checkpoint: the copies of [`Decoder::ckpt_parts`] and the bookkeeping that goes with them.
pub(super) struct Slot {
    pub(super) len: u32,
    pub(super) h_src: HSrc,
    pub(super) mtp_pos: u32,
    pub(super) buf: Buffer,
    /// XT52: timeline signal value of an in-flight staged drain into `buf` (0 = landed or sync).
    drain_val: u64,
}

/// A sequence moved out of the decoder ([`Decoder::park`]). Give it back to [`Decoder::unpark`] or
/// [`Decoder::unpark_drop`]: it owns host memory.
pub struct Parked {
    len: u32,
    /// The sequence was longer than the ring of a tiered cache at park time.
    /// (Storage is paged either way — XT82 Step 2a collapsed the shelf to one
    /// format; `handed` remains the shelf-exclusivity classification.)
    handed: bool,
    /// Lazy park (`MOE_PARK_LAZY=1`): the payload was NOT copied into pages —
    /// it stays in the decoder's planes (GPU caches + host mirrors) as the sole
    /// copy. [`Decoder::copy_out_resident`] converts the entry to a paged one
    /// when another session needs the planes; until then the entry must never
    /// be evicted or overwritten (invariants 1/2).
    resident: bool,
    slots: Vec<Slot>,
    /// The park's payload as page-store entry ids (one per 1024-cell page,
    /// shared with other entries holding identical token ranges).
    pub(crate) pages: Vec<usize>,
    /// Logical payload bytes of this entry's pages (shared pages counted in
    /// full here; the physical charge lives in the store's allocations).
    pub(crate) page_bytes: u64,
    /// Pages satisfied from the store without copying at park time.
    pub(crate) shared_pages: u32,
}

impl Parked {
    /// Positions held.
    pub fn len(&self) -> u32 {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Sequence length of the latest checkpoint at or before `max`, if any.
    pub fn checkpoint_at(&self, max: u32) -> Option<u32> {
        self.slots.iter().rev().map(|s| s.len).find(|&l| l <= max)
    }
    /// Whether the sequence holds host blocks of the tiered cache instead of a copy of its cells.
    pub fn handed(&self) -> bool {
        self.handed
    }
    /// Whether the payload is still in the decoder's planes (lazy park): the
    /// pages are empty and the planes are the only copy of the KV cells.
    pub fn resident(&self) -> bool {
        self.resident
    }
    /// Lazy park: convert a resident entry to a paged one after its deferred
    /// copy-out ([`Decoder::copy_out_resident`]) populated `pages`.
    pub(crate) fn set_paged(&mut self, pages: Vec<usize>, page_bytes: u64, shared_pages: u32) {
        debug_assert!(self.resident);
        self.pages = pages;
        self.page_bytes = page_bytes;
        self.shared_pages = shared_pages;
        self.resident = false;
    }

    /// XT85-trim: the entry was cut back to `cut` positions (its tail pages released and
    /// the slots above dropped by the caller); the length must follow.
    pub(crate) fn set_len(&mut self, cut: u32) {
        self.len = cut;
    }
    /// Bytes of the pages a handed-classified sequence holds (its full paged
    /// payload; reported as parked-plane bytes, charged in [`Self::bytes`]).
    pub fn host_bytes(&self) -> u64 {
        if self.handed { self.page_bytes } else { 0 }
    }
    pub(crate) fn checkpoints(&self) -> Vec<u32> {
        self.slots.iter().map(|s| s.len).collect()
    }
    /// Host bytes held (logical paged payload + checkpoint slots).
    pub fn bytes(&self) -> u64 {
        self.page_bytes + self.slots.iter().map(|s| s.buf.size).sum::<u64>()
    }
}

impl<'g> Decoder<'g> {
    /// All checkpoint buffers on this decoder have the same size, including parked ones.
    pub(crate) fn checkpoint_bytes(&self) -> u64 {
        let bytes = self.ckpt_parts().iter().map(|p| p.2).sum::<u64>();
        debug_assert_eq!(bytes * CKPT_SLOTS as u64, checkpoint_capacity(1));
        bytes
    }

    /// Apply a committed parking plan. The other checkpoints remain resumable.
    pub(crate) fn park_thin(&mut self, p: &mut Parked, drop: &[u32]) {
        let (go, stay): (Vec<Slot>, Vec<Slot>) = std::mem::take(&mut p.slots)
            .into_iter()
            .partition(|s| drop.contains(&s.len));
        debug_assert_eq!(go.len(), drop.len());
        p.slots = stay;
        self.slot_free.extend(go.into_iter().map(|s| s.buf));
        self.trim_free_slots();
    }

    /// (source buffer, offset, bytes) of everything that cannot be cut back to an earlier sequence
    /// length: GDN states + conv windows, the PLE conv history, the final residual (the MTP block's
    /// hidden row of the last position) and the raw-key ring of every attention cache (trunk + MTP).
    /// K/V cells and pooled indexer keys need no copy: what lies beyond the sequence is rewritten
    /// before it is read, and a pooled key is rebuilt from the ring when its block closes.
    pub(super) fn ckpt_parts(&self) -> Vec<(&Buffer, u64, u64)> {
        let sc = &self.scratch.buffer;
        let mut v = vec![
            (&self.states.buffer, 0, self.states.buffer.size),
            (sc, self.ple_win - sc.addr, WIN_BYTES),
            (sc, self.res_final - sc.addr, 8192 * 4),
        ];
        let c = self.cache_layout();
        for (i, b) in self.caches.iter().enumerate() {
            let (src, offset) = self.sweep_index(i).map_or((b, c.ring()), |(pool, o)| {
                (pool, o + u64::from(self.ctx) * 64)
            });
            v.push((src, offset, 8 * 128 * 2));
        }
        v
    }

    /// Brings the sequence, `len` positions long, into the form a plain step leaves: the hidden row of
    /// position `len - 1` in the step's final residual and the accepted window columns committed.
    /// Nothing of it then lives in the window or prefill scratch. `mtp_tok` as for
    /// [`Decoder::checkpoint`].
    pub(crate) fn settle(&mut self, len: u32, mtp_tok: Option<u32>) -> Result<()> {
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        let sc = &self.scratch.buffer;
        let dst = self.res_final - sc.addr;
        match self.h_src {
            HSrc::Zero => assert_eq!(len, 0),
            HSrc::Plain { next } => assert_eq!(len, next, "checkpoint at the sequence end"),
            HSrc::Chunk { next } => {
                assert_eq!(len, next, "checkpoint at the sequence end");
                let pf = self.pf.as_ref().unwrap();
                let src = self.pf_last.1 + (self.pf_last.0 as u64 - 1) * 8192 * 4 - pf.buf.addr;
                self.gpu.once(|r| r.copy(&pf.buf, src, sc, dst, 8192 * 4))?;
                self.h_src = HSrc::Plain { next };
            }
            HSrc::Win { pos0, n } => {
                assert_eq!(len, pos0 + n, "checkpoint at the sequence end");
                if let Some(tok) = mtp_tok {
                    self.draft(tok, len, 0)?;
                    self.mtp_pos = len;
                }
                let (sc, ws) = (&self.scratch.buffer, &self.wscratch.buffer);
                let src = self.win_last.1 + (n as u64 - 1) * 8192 * 4 - ws.addr;
                self.gpu.once(|r| r.copy(ws, src, sc, dst, 8192 * 4))?;
                self.h_src = HSrc::Plain { next: len };
            }
            // no hidden row (a chunk without MTP cells): fine as long as nobody drafts
            HSrc::Lost => {}
        }
        self.flush()
    }

    /// Saves the recurrent state of the sequence as it is now (TODO 7.0 / 7.6) in a checkpoint slot
    /// (66 MB of host memory, one GPU copy). `len` = the sequence length, i.e. the position the next step
    /// decodes. [`Decoder::restore`] brings the decoder back to this point however far the sequence has
    /// grown since. At most [`CKPT_SLOTS`] are kept: when they are full, the one whose loss leaves the
    /// smallest gap goes (never the newest).
    ///
    /// Works after a reset, a step, a prefill chunk or an accepted window. The decoder is left in the
    /// form a plain step leaves it in — window columns committed, the hidden row of position `len - 1`
    /// in the step's final residual — which is also what `restore` re-creates, so decoding continues
    /// the same way from here whether or not a restore happened in between. After a window the MTP cache
    /// is one catch-up behind: `mtp_tok` = the token at position `len` if the MTP cache is in use (its
    /// cell is written as a by-product and rewritten by the next draft), `None` if it is not.
    pub fn checkpoint(&mut self, len: u32, mtp_tok: Option<u32>) -> Result<()> {
        self.settle(len, mtp_tok)?;
        let buf = self.ckpt_buffer(len)?;
        let parts = self.ckpt_parts();
        // XT52 (`CKPT_ASYNC=1`): snapshot the parts into device staging (sync, ~0.2 ms), then drain
        // staging -> host on the DMA queue without blocking the compute queue; `drain_val` fences the
        // restores and any reuse of `buf`. Without staging: one sync D2H copy, as before.
        let mut drain_val = 0;
        if let (Some(stg), Some(sem)) = (self.ckpt_staging.as_ref(), self.ckpt_sem) {
            // the previous drain must land before staging is overwritten; a wait on an already
            // signaled timeline value returns at once, so this is free in steady state
            if self.ckpt_drain_val > 0 {
                // This wait proves the previous drain landed, so its command buffer may be
                // released; the `ckpt_cmds` assignment below does that (freeing an in-flight cb
                // is what corrupted execution and faulted the card in the first XT52 attempt).
                self.gpu.wait_semaphore(sem, self.ckpt_drain_val)?;
            }
            let snap = self.gpu.once(|r| {
                let mut o = 0;
                for (b, off, n) in &parts {
                    r.copy(b, *off, stg, o, *n);
                    o += n;
                }
            });
            if let Err(e) = snap {
                self.slot_free.push(buf);
                return Err(e);
            }
            let n: u64 = parts.iter().map(|p| p.2).sum();
            let cmds = self.gpu.record(false).and_then(|mut dr| {
                dr.copy(stg, 0, &buf, 0, n);
                dr.finish()
            });
            match cmds {
                Ok(cmds) => {
                    self.ckpt_drain_val += 1;
                    drain_val = self.ckpt_drain_val;
                    if let Err(e) = self
                        .gpu
                        .submit_async(&cmds, true, None, Some((sem, drain_val)))
                    {
                        // Review F1: roll the counter back so the next checkpoint's fence does
                        // not wait forever for a signal that was never submitted.
                        self.ckpt_drain_val -= 1;
                        self.slot_free.push(buf);
                        return Err(e);
                    }
                    // hold the cb until the next fence proves this drain landed; the assignment
                    // drops the previous (already-landed) one back to the pool safely
                    self.ckpt_cmds = Some(cmds);
                }
                Err(e) => {
                    self.slot_free.push(buf);
                    return Err(e);
                }
            }
        } else {
            let r = self.gpu.once(|r| {
                let mut o = 0;
                for (b, off, n) in &parts {
                    r.copy(b, *off, &buf, o, *n);
                    o += n;
                }
            });
            if let Err(e) = r {
                self.slot_free.push(buf);
                return Err(e);
            }
        }
        let s = Slot {
            len,
            h_src: self.h_src,
            mtp_pos: self.mtp_pos,
            buf,
            drain_val,
        };
        let at = self.slots.partition_point(|x| x.len < len);
        self.slots.insert(at, s);
        Ok(())
    }

    /// The buffer for a checkpoint at `len`: that of the one it replaces, a free one or a new one.
    fn ckpt_buffer(&mut self, len: u32) -> Result<Buffer> {
        Ok(match self.slots.iter().position(|s| s.len == len) {
            Some(i) => self.slots.remove(i).buf,
            None => {
                if self.slots.len() >= CKPT_SLOTS {
                    // the slot whose removal joins the two smallest neighbouring gaps
                    let l = |i: usize| self.slots[i].len;
                    let i = (0..self.slots.len() - 1)
                        .min_by_key(|&i| l(i + 1) - if i == 0 { 0 } else { l(i - 1) })
                        .unwrap();
                    let b = self.slots.remove(i).buf;
                    self.slot_free.push(b);
                }
                match self.slot_free.pop() {
                    Some(b) => b,
                    None => {
                        let n = self.checkpoint_bytes();
                        self.cache_room(n, HOST_KEEP, false)?;
                        self.cache_buffer(n)?
                    }
                }
            }
        })
    }

    /// Sequence length of the latest checkpoint at or before `max`, if any.
    pub fn checkpoint_at(&self, max: u32) -> Option<u32> {
        self.slots.iter().rev().map(|s| s.len).find(|&l| l <= max)
    }

    /// Sequence lengths of the checkpoints held, ascending.
    pub fn checkpoints(&self) -> Vec<u32> {
        self.slots.iter().map(|s| s.len).collect()
    }

    /// Drops the checkpoints beyond `len` (with `at`: the one at `len` too): call it when the sequence
    /// leaves the old one at `len`, they are no longer prefixes of it.
    pub fn checkpoint_trim(&mut self, len: u32, at: bool) {
        let keep = self
            .slots
            .partition_point(|s| s.len < len || (!at && s.len == len));
        for s in self.slots.drain(keep..) {
            self.slot_free.push(s.buf);
        }
    }

    /// Drops the checkpoint at `len`, if there is one.
    pub fn checkpoint_drop(&mut self, len: u32) {
        if let Some(i) = self.slots.iter().position(|s| s.len == len) {
            let b = self.slots.remove(i).buf;
            self.slot_free.push(b);
        }
    }

    /// Cuts the sequence back to the checkpoint at `len` ([`Decoder::checkpoint_at`]): the next step
    /// decodes that position, exactly as if the later tokens had never been decoded (pending window
    /// columns are dropped). Checkpoints stay; drop the later ones with [`Decoder::checkpoint_trim`] if
    /// the sequence continues differently.
    pub fn restore(&mut self, len: u32) -> Result<()> {
        let s = self
            .slots
            .iter()
            .find(|s| s.len == len)
            .expect("no checkpoint at this length");
        // XT52: a staged drain may still be in flight into this slot; the timeline wait returns at
        // once once it has landed.
        if s.drain_val > 0
            && let Some(sem) = self.ckpt_sem
        {
            self.gpu.wait_semaphore(sem, s.drain_val)?;
        }
        Self::restore_slot(self.gpu, &self.ckpt_parts(), s)?;
        self.commit = 0;
        self.step_first = None;
        self.awaiting = 0;
        self.h_src = s.h_src;
        self.mtp_pos = s.mtp_pos;
        Ok(())
    }

    /// [`Decoder::restore`] from a checkpoint of a sequence that was just parked: the decoder still
    /// holds its cells, so a new sequence that shares the first `len` tokens can start there. (Of a
    /// sequence that was handed over it holds the ring only: the cells below `len` are copied from
    /// the parked host blocks, host → host.)
    pub fn restore_from(&mut self, p: &Parked, len: u32) -> Result<()> {
        let s = p
            .slots
            .iter()
            .find(|s| s.len == len)
            .expect("no checkpoint at this length");
        // XT52: fence an in-flight staged drain into the parked slot before anything reads it.
        if s.drain_val > 0
            && let Some(sem) = self.ckpt_sem
        {
            self.gpu.wait_semaphore(sem, s.drain_val)?;
        }
        if p.handed {
            // The cells went with the parked sequence (into its pages): the
            // kept prefix is materialized back (ring or host planes by length,
            // with the matching tier bookkeeping in `restore_pages`).
            self.restore_pages(p, len)?;
        }
        Self::restore_slot(self.gpu, &self.ckpt_parts(), s)?;
        self.commit = 0;
        self.step_first = None;
        self.awaiting = 0;
        self.h_src = s.h_src;
        self.mtp_pos = s.mtp_pos;
        Ok(())
    }

    /// Optional timestamps for the copy commands themselves. Never change
    /// queue ordering or submit anything after a failed recording.
    pub(super) fn copy_span(
        gpu: &Gpu,
        us: Option<&mut f64>,
        record: impl FnOnce(&mut gpu::Recorder<'_>),
    ) -> Result<()> {
        let Some(us) = us else {
            return gpu.once(record);
        };
        let mut r = gpu.record_span()?;
        record(&mut r);
        let commands = r.finish()?;
        if let Some(t) = gpu.run(&commands)? {
            *us += t.total_us;
        }
        Ok(())
    }

    pub(super) fn restore_slot(gpu: &Gpu, parts: &[(&Buffer, u64, u64)], s: &Slot) -> Result<()> {
        Self::restore_slot_span(gpu, parts, s, None)
    }

    pub(super) fn restore_slot_span(
        gpu: &Gpu,
        parts: &[(&Buffer, u64, u64)],
        s: &Slot,
        us: Option<&mut f64>,
    ) -> Result<()> {
        Self::copy_span(gpu, us, |r| {
            let mut o = 0;
            for (b, off, n) in parts {
                r.copy(&s.buf, o, b, *off, *n);
                o += n;
            }
        })
    }
}

#[cfg(test)]
mod switch;
