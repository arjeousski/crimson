//! Resident sequences (TODO MA2): a decoder built for `seqs` > 1 holds that many sequences on the
//! card and works on one of them at a time. [`Decoder::seq_switch`] changes which — no cell is copied.
//!
//! Per sequence: the GDN state blocks, the attention caches (planes, pooled keys, raw-key rings; with a
//! tiered cache also its host blocks and slot blocks), the M-RoPE table of a vision decoder, its
//! checkpoints, the tier bookkeeping with the kernel forms that go with its depth, and its recorded
//! command buffers (the addresses of all of the above live in them). Everything else is shared: the
//! weights, the kernels, the step buffer, the scratch of steps, windows and prefill, the draft
//! shortlist, the free checkpoint buffers and the spare host blocks.
//!
//! Two pieces of a sequence live in the shared step scratch — the PLE conv history and the final
//! residual (the hidden row of its last position) — and a window leaves accepted columns in the shared
//! window scratch. A switch therefore first brings the sequence into the form a plain step leaves
//! ([`Decoder::settle`], as a checkpoint does) and moves those two pieces (328 KB) into the
//! sequence's home buffer; the other's come back from its home.
//!
//! The decoder's own fields always describe the sequence it works on; the others wait in
//! `Decoder::seats`. A decoder built for one sequence has none of this: no seats, no homes.

use super::*;

mod fork;
mod report;

/// A resident sequence the decoder is not working on.
pub(super) struct Seat<'g> {
    pub(super) states: Arena,
    pub(super) caches: Vec<Buffer>,
    pub(super) hosts: Vec<Buffer>,
    pub(super) slotbufs: Vec<Buffer>,
    pub(super) mpos: Option<Buffer>,
    mpos_tail: (u32, u32),
    tier: [tier::Tier; 2],
    slot_top: [u32; 2],
    /// `AttnKernels::shallow` and `topk_one` as its recordings were made.
    pub(super) forms: (bool, bool),
    pub(super) h_src: HSrc,
    pub(super) mtp_pos: u32,
    pub(super) step_first: Option<u32>,
    slots: Vec<Slot>,
    cmd: Option<Commands<'g>>,
    cmd_quiet: Option<Commands<'g>>,
    cmd_mtp: Option<Commands<'g>>,
    cmd_win: [Option<(Commands<'g>, u64)>; MAX_COLS],
    cmd_winq: [Option<(Commands<'g>, u64)>; MAX_COLS],
    cmd_flush: Option<Commands<'g>>,
    cmd_draft: HashMap<(u64, u32, u32), Commands<'g>>,
    /// Its commit stores for windows it shares with the decoder's sequence (TODO MA3,
    /// `decode/pair.rs`): what `Decoder::gdn_stores` and `ple_store` are for that one.
    pub(super) stores: Arena,
    pub(super) gdn_stores: Vec<Option<GdnStore>>,
    pub(super) ple_store: u64,
    /// In a shared window: columns of its last window to commit / still open, the position and the
    /// column of its first one there. All 0 otherwise (a sequence that waits is settled).
    pub(super) commit: u32,
    pub(super) awaiting: u32,
    pub(super) win_pos: u32,
    pub(super) c0: u32,
}

/// Bytes of a home buffer: the PLE conv history and the final residual.
pub(super) const HOME: [u64; 2] = [WIN_BYTES, 8192 * 4];

impl<'g> Seat<'g> {
    fn drop_cmds(&mut self) {
        self.cmd = None;
        self.cmd_quiet = None;
        self.cmd_mtp = None;
        self.cmd_win = [None, None, None, None];
        self.cmd_winq = [None, None, None, None];
        self.cmd_flush = None;
        self.cmd_draft.clear();
    }

    fn free(mut self, g: &Gpu, slot_free: &mut Vec<Buffer>) {
        self.drop_cmds();
        g.free(self.states.buffer);
        g.free(self.stores.buffer);
        for b in (self.caches.into_iter())
            .chain(self.hosts)
            .chain(self.slotbufs)
            .chain(self.mpos)
        {
            g.free(b);
        }
        slot_free.extend(self.slots.into_iter().map(|s| s.buf));
    }
}

impl<'g> Decoder<'g> {
    /// Whether the sequence stands behind a verify window: its accepted columns not yet settled, or
    /// settled for a switch since ([`Decoder::step_first`]).
    pub fn after_window(&self) -> bool {
        match self.h_src {
            HSrc::Win { .. } => true,
            HSrc::Plain { next } => self.step_first == Some(next),
            _ => false,
        }
    }

    /// Tells the decoder that the sequence, which it holds settled at `len`, stood behind a window
    /// there before it was put away (parked, [`Decoder::after_window`]): its next prompt takes the
    /// quiet step first that it would have taken had it never left, and so gets the same bits.
    pub fn step_first(&mut self, len: u32) {
        self.step_first = Some(len);
    }

    /// Resident sequences ([`Decoder::with_seqs`]); 1 unless built for more.
    pub fn seq_count(&self) -> usize {
        self.seats.len().max(1)
    }

    /// The resident sequence the decoder works on.
    pub fn seq_active(&self) -> usize {
        self.seat
    }

    /// [`Decoder::checkpoint_at`] for resident sequence `seq`.
    pub fn seq_checkpoint_at(&self, seq: usize, max: u32) -> Option<u32> {
        if seq == self.seat {
            return self.checkpoint_at(max);
        }
        let s = self.seats[seq].as_ref().expect("a resident sequence");
        s.slots.iter().rev().map(|s| s.len).find(|&l| l <= max)
    }

    /// A sequence with the buffers of the decoder's own, empty.
    fn seat_new(&self) -> Result<Seat<'g>> {
        let g = self.gpu;
        let n_gdn = (0..N_LAYER).filter(|&i| !is_attn(i)).count() as u64;
        let store: u64 = (GdnStore::BYTES.iter())
            .map(|b| b.next_multiple_of(256))
            .sum();
        let states = g.arena(Heap::Device, self.states.buffer.size)?;
        let stores = match g.arena(
            Heap::Device,
            n_gdn * store + STORE_BYTES.next_multiple_of(256),
        ) {
            Ok(a) => a,
            Err(e) => {
                g.free(states.buffer);
                return Err(e);
            }
        };
        let mut s = Seat {
            states,
            stores,
            gdn_stores: Vec::new(),
            ple_store: 0,
            commit: 0,
            awaiting: 0,
            win_pos: 0,
            c0: 0,
            caches: Vec::new(),
            hosts: Vec::new(),
            slotbufs: Vec::new(),
            mpos: None,
            mpos_tail: (0, 0),
            tier: Default::default(),
            // the maps are emptied by the first submission
            slot_top: [u32::MAX; 2],
            forms: (self.k.attn.shallow, self.k.attn.topk_one),
            h_src: HSrc::Zero,
            mtp_pos: 0,
            step_first: None,
            slots: Vec::new(),
            cmd: None,
            cmd_quiet: None,
            cmd_mtp: None,
            cmd_win: [None, None, None, None],
            cmd_winq: [None, None, None, None],
            cmd_flush: None,
            cmd_draft: HashMap::new(),
        };
        let made = (|| -> Result<()> {
            for b in &self.caches {
                s.caches.push(g.buffer(Heap::Device, b.size)?);
            }
            for b in &self.hosts {
                s.hosts.push(g.buffer(Heap::Host, b.size)?);
            }
            for b in &self.slotbufs {
                s.slotbufs.push(g.buffer(Heap::Device, b.size)?);
            }
            if let Some(b) = &self.mpos {
                let mut m = g.buffer(Heap::Bar, b.size)?;
                // SAFETY: nothing on the GPU uses the new buffer yet
                for (cell, w) in unsafe { m.bytes_mut() }.chunks_exact_mut(16).enumerate() {
                    for a in 0..3 {
                        w[4 * a..4 * a + 4].copy_from_slice(&(cell as u32).to_le_bytes());
                    }
                }
                s.mpos = Some(m);
            }
            for il in 0..N_LAYER {
                s.gdn_stores.push(if is_attn(il) {
                    None
                } else {
                    Some(GdnStore {
                        raw: s.stores.alloc(GdnStore::BYTES[0])?.addr,
                        qkv: s.stores.alloc(GdnStore::BYTES[1])?.addr,
                        ba: s.stores.alloc(GdnStore::BYTES[2])?.addr,
                    })
                });
            }
            s.ple_store = s.stores.alloc(STORE_BYTES)?.addr;
            let (st, so) = (&s.states.buffer, &s.stores.buffer);
            g.once(|r| {
                r.fill(st, 0, st.size, 0);
                r.fill(so, 0, so.size, 0);
            })
        })();
        match made {
            Ok(()) => Ok(s),
            Err(e) => {
                s.free(g, &mut Vec::new());
                Err(e)
            }
        }
    }

    /// Gives a new decoder its other resident sequences (`seqs` in all), each empty.
    pub(super) fn seats_alloc(&mut self, seqs: usize) -> Result<()> {
        assert!(seqs >= 1 && self.seats.is_empty());
        if seqs == 1 {
            return Ok(());
        }
        let g = self.gpu;
        let bytes: u64 = HOME.iter().map(|b| b.next_multiple_of(256)).sum();
        self.seats.push(None);
        for _ in 0..seqs {
            let h = g.buffer(Heap::Device, bytes)?;
            let r = g.once(|r| r.fill(&h, 0, h.size, 0));
            self.homes.push(h);
            r?;
        }
        for _ in 1..seqs {
            let s = self.seat_new()?;
            self.seats.push(Some(s));
        }
        Ok(())
    }

    pub(super) fn seats_free(&mut self) {
        let g = self.gpu;
        for s in self.seats.drain(..).flatten() {
            s.free(g, &mut self.slot_free);
        }
        for b in self.homes.drain(..) {
            g.free(b);
        }
    }

    /// Drops the recorded command buffers of the sequences the decoder is not working on: call it
    /// with every change that all recordings depend on (they are recorded again on first use).
    pub(super) fn seats_stale(&mut self) {
        for s in self.seats.iter_mut().flatten() {
            s.drop_cmds();
        }
    }

    /// Exchanges everything of a sequence between the decoder's fields and `s`.
    pub(super) fn seat_swap(&mut self, s: &mut Seat<'g>) {
        self.seated_pages.clear();
        use std::mem::swap;
        swap(&mut self.states, &mut s.states);
        swap(&mut self.caches, &mut s.caches);
        swap(&mut self.hosts, &mut s.hosts);
        swap(&mut self.slotbufs, &mut s.slotbufs);
        swap(&mut self.mpos, &mut s.mpos);
        swap(&mut self.mpos_tail, &mut s.mpos_tail);
        swap(&mut self.tier, &mut s.tier);
        swap(&mut self.slot_top, &mut s.slot_top);
        swap(&mut self.k.attn.shallow, &mut s.forms.0);
        swap(&mut self.k.attn.topk_one, &mut s.forms.1);
        swap(&mut self.h_src, &mut s.h_src);
        swap(&mut self.mtp_pos, &mut s.mtp_pos);
        swap(&mut self.step_first, &mut s.step_first);
        swap(&mut self.slots, &mut s.slots);
        swap(&mut self.cmd, &mut s.cmd);
        swap(&mut self.cmd_quiet, &mut s.cmd_quiet);
        swap(&mut self.cmd_mtp, &mut s.cmd_mtp);
        swap(&mut self.cmd_win, &mut s.cmd_win);
        swap(&mut self.cmd_winq, &mut s.cmd_winq);
        swap(&mut self.cmd_flush, &mut s.cmd_flush);
        swap(&mut self.cmd_draft, &mut s.cmd_draft);
    }

    /// Gives every layer the addresses of the buffers the decoder holds now; `old_states` = the
    /// address of the state blocks the layers still point into.
    pub(super) fn repoint(&mut self, old_states: u64) {
        let new_states = self.states.buffer.addr;
        let (mut c, mut h, mut sl) = (self.caches.iter(), self.hosts.iter(), self.slotbufs.iter());
        let mut fix = |cache: &mut AttnCache| {
            cache.base = c.next().unwrap().addr;
            if let Some(b) = h.next() {
                cache.host = b.addr;
            }
            if let Some(b) = sl.next() {
                cache.slot = b.addr;
            }
        };
        for l in &mut self.layers {
            match &mut l.mixer {
                Mixer::Gdn(_, st) => *st = *st - old_states + new_states,
                Mixer::Attn(_, cache) => fix(cache),
            }
        }
        fix(&mut self.mtp.cache);
        assert!(c.next().is_none());
        if let Some(b) = &self.mpos {
            self.k.attn.mpos = b.addr;
        }
    }

    /// Makes resident sequence `to` the one the decoder works on (TODO MA2); no-op when it is.
    /// `end` = (length, `mtp_tok`) of the sequence that is left, as for [`Decoder::checkpoint`]: it is
    /// brought into the form a plain step leaves and goes on from there when the decoder comes back
    /// to it, with its checkpoints. `None`: its state is not needed again (it is reset or restored
    /// from one of its checkpoints before it is used). The sequence switched to stands where it was
    /// left; a sequence never used is empty.
    pub fn seq_switch(&mut self, to: usize, end: Option<(u32, Option<u32>)>) -> Result<()> {
        assert!(to < self.seq_count(), "resident sequence {to}");
        if to == self.seat {
            return Ok(());
        }
        assert!(
            self.split.is_none() && self.pair.is_none(),
            "a shared window is open"
        );
        match end {
            Some((len, mtp_tok)) => {
                let win = matches!(self.h_src, HSrc::Win { .. });
                self.settle(len, mtp_tok)?;
                if win {
                    self.step_first = Some(len);
                }
            }
            None => {
                (self.commit, self.awaiting) = (0, 0);
                self.step_first = None;
                if self.h_src != HSrc::Zero {
                    self.h_src = HSrc::Lost;
                }
            }
        }
        let sc = &self.scratch.buffer;
        let parts = [self.ple_win - sc.addr, self.res_final - sc.addr];
        let (out, inn) = (&self.homes[self.seat], &self.homes[to]);
        self.gpu.once(|r| {
            let mut o = 0;
            for (off, n) in parts.iter().zip(HOME) {
                r.copy(sc, *off, out, o, n);
                o += n.next_multiple_of(256);
            }
            r.barrier();
            let mut o = 0;
            for (off, n) in parts.iter().zip(HOME) {
                r.copy(inn, o, sc, *off, n);
                o += n.next_multiple_of(256);
            }
        })?;
        let mut s = self.seats[to].take().expect("a resident sequence");
        let old = self.states.buffer.addr;
        self.seat_swap(&mut s);
        self.seats[self.seat] = Some(s);
        self.seat = to;
        self.repoint(old);
        // the expert log's windows are recorded on the sequence that was left
        self.elog_clear_cmds();
        if self.cmd.is_none() {
            self.rerecord()?;
        }
        Ok(())
    }
}
