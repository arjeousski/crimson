//! Checkpoints inside an expert batch. The batch goes through the trunk layer by layer, so no moment has
//! the whole state at a chunk's end; each part is copied out when its layer has passed that chunk.

use super::*;

/// A part of [`Decoder::ckpt_parts`] that is final at a chunk's end.
pub(in crate::decode) enum Saved<'a> {
    /// A trunk layer's recurrent state: GDN state and conv window, or the cache's raw-key ring.
    Layer(usize),
    /// The PLE conv history.
    Ple,
    /// The MTP cache's raw-key ring.
    Mtp,
    /// The chunk's last hidden row, at this offset.
    Hidden(&'a Buffer, u64),
}

impl<'g> Decoder<'g> {
    /// Reserves a checkpoint at `len`, the end of a chunk inside the batch that is decoded next: its
    /// [`Decoder::prefill`] fills it with what [`Decoder::checkpoint`] would save there between two
    /// chunks, or drops it if the batch fails. `mtp` as for that call.
    pub(crate) fn checkpoint_ahead(&mut self, len: u32, mtp: bool) -> Result<()> {
        let buf = self.ckpt_buffer(len)?;
        let s = Slot {
            len,
            h_src: if mtp {
                HSrc::Plain { next: len }
            } else {
                HSrc::Lost
            },
            mtp_pos: if mtp { len } else { self.mtp_pos },
            buf,
            drain_val: 0,
        };
        let at = self.slots.partition_point(|x| x.len < len);
        self.slots.insert(at, s);
        self.ahead.push(len);
        Ok(())
    }

    pub(crate) fn discard_ahead(&mut self) {
        for len in std::mem::take(&mut self.ahead) {
            self.checkpoint_drop(len);
        }
    }

    /// Prefill one text batch and take exact checkpoints at its inner
    /// chunk ends. No half-written slots survive a failed reservation or run.
    pub fn prefill_marked(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
        mtp: bool,
        ends: &[u32],
    ) -> Result<Option<gpu::Timings>> {
        if !self.prefill_fits(pos, toks.len().try_into().unwrap_or(u32::MAX))
            || ends.windows(2).any(|p| p[0] >= p[1])
            || ends.iter().any(|&e| {
                e <= pos || (e - pos) as usize >= toks.len() || !(e - pos).is_multiple_of(pf_max())
            })
        {
            return Err(gpu::Error::Shader(
                "invalid expert batch or checkpoint positions".into(),
            ));
        }
        for &end in ends {
            if let Err(e) = self.checkpoint_ahead(end, mtp) {
                self.discard_ahead();
                return Err(e);
            }
        }
        self.prefill(toks, pos, ples, mtp)
    }

    /// Copies `what` into the checkpoint reserved at `len`, if there is one. The caller has a barrier
    /// before it and one before the state moves on.
    pub(in crate::decode) fn save_ahead(&self, r: &mut Recorder<'g>, len: u32, what: Saved) {
        if !self.ahead.contains(&len) {
            return;
        }
        // a later reservation can have taken its slot
        let Some(slot) = self.slots.iter().find(|s| s.len == len) else {
            return;
        };
        // the part's place in the slot: its own offset in the part of `ckpt_parts` it belongs to
        let parts = self.ckpt_parts();
        let start = |i: usize| parts[..i].iter().map(|p| p.2).sum::<u64>();
        let whole = |r: &mut Recorder<'g>, i: usize| {
            let (b, off, n) = parts[i];
            r.copy(b, off, &slot.buf, start(i), n);
        };
        const PLE: usize = 1;
        const HIDDEN: usize = 2;
        const RINGS: usize = 3;
        match what {
            Saved::Layer(il) => match &self.layers[il].mixer {
                Mixer::Gdn(_, state) => {
                    let off = state - parts[0].0.addr;
                    r.copy(parts[0].0, off, &slot.buf, off, crate::gdn::GdnState::BYTES);
                }
                Mixer::Attn(..) => whole(r, RINGS + il / 4),
            },
            Saved::Ple => whole(r, PLE),
            Saved::Mtp => whole(r, parts.len() - 1),
            Saved::Hidden(b, off) => r.copy(b, off, &slot.buf, start(HIDDEN), parts[HIDDEN].2),
        }
    }
}
