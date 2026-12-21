//! Read-backs for tests and timing switches.

use super::*;

/// Snapshot buffer layout: 40 residuals of 32 KiB, then 10 × (u32[512] blocks + u32 count, padded),
/// then 10 × f32[512] indexer queries.
pub(super) const SNAP_SEL: u64 = 40 * 32768;
pub(super) const SNAP_SEL_BYTES: u64 = 2048 + 256;
pub(super) const SNAP_IQ: u64 = SNAP_SEL + 10 * SNAP_SEL_BYTES;
pub(super) const SNAP_IQ_BYTES: u64 = 2048;
const SNAP_BYTES: u64 = SNAP_IQ + 10 * SNAP_IQ_BYTES;

/// Debug copies of one step ([`Decoder::snapshots`]).
pub struct Snapshots {
    /// Residual [4 × 2048] after each of the 40 layers.
    pub res: Vec<Vec<f32>>,
    /// Per attention layer (3, 7, …, 39): selected indexer blocks, ascending.
    pub sel: Vec<Vec<u32>>,
    /// Per attention layer: the indexer queries [4 heads × 128], normed and rotated, as the score
    /// kernel read them (TODO NR3: with the pooled keys of [`Decoder::cache_read`] the score of every
    /// block can be computed again on the host).
    pub iq: Vec<Vec<f32>>,
}

impl<'g> Decoder<'g> {
    pub(super) fn free_debug_buffers(&mut self) {
        for buf in [self.snap.take(), self.pf_sel.take()].into_iter().flatten() {
            self.gpu.free(buf);
        }
        #[cfg(feature = "qsa-trace")]
        if let Some(dump) = self.qsa.take() {
            self.gpu.free(dump.buf);
        }
    }

    /// Debug / test: `len` bytes at `off` of the cache block of attention layer `i` (0..10 = layers 3, 7,
    /// …, 39; 10 = the MTP block), laid out as [`AttnCache`] describes.
    pub fn cache_read(&self, i: usize, off: u64, len: usize) -> Result<Vec<u8>> {
        let mut b = vec![0u8; len];
        self.gpu.download(&self.caches[i], off, &mut b)?;
        Ok(b)
    }

    /// Reads the residual after the last layer of the last step (= `h_nextn`, the MTP input).
    pub fn residual(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; 8192 * 4];
        self.gpu.download(
            &self.scratch.buffer,
            self.res_final - self.scratch.buffer.addr,
            &mut b,
        )?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Re-records the step with (or without) timestamps at its start and end only: `step` then returns
    /// the GPU time of the whole step in `Timings::total_us`.
    pub fn set_span(&mut self, span: bool) -> Result<()> {
        if self.span != span {
            self.span = span;
            self.rerecord_every()?;
        }
        Ok(())
    }

    /// Re-records the step with (or without) a GPU timestamp after every dispatch.
    pub fn set_timed(&mut self, timed: bool) -> Result<()> {
        if self.timed != timed {
            self.timed = timed;
            self.rerecord_every()?;
        }
        Ok(())
    }

    /// Timing ablation (TODO B8): re-records the step and the windows without the kernel families in
    /// `families` (comma-separated: mixers, gdn, attn, ple, moe = routed + shared, routed, shared, head,
    /// sampler; "" = all). Barriers stay. Results are wrong then, only the GPU time means anything; the
    /// buffers a skipped family would write keep their last values. Starts from `DECODE_SKIP`.
    pub fn set_skip(&mut self, families: &str) -> Result<()> {
        if self.skip != families {
            self.skip = families.to_string();
            self.rerecord_every()?;
        }
        Ok(())
    }

    /// KT3. Change the decode router between timed batches. Prefill keeps the original.
    #[cfg(feature = "kernel-tuning")]
    pub fn set_route(&mut self, name: &str) -> Result<()> {
        self.k.moe.select_route(self.gpu, name)?;
        self.rerecord_every()
    }

    /// KT3. Change the Q8 sparse or indexer pipeline between batches on an untiered cache.
    #[cfg(feature = "kernel-tuning")]
    pub fn set_attention_grid(&mut self, name: &str) -> Result<()> {
        assert!(
            self.kv_q8 && self.k.attn.hot == 0 && !self.k.attn.win_score && !self.k.attn.xp_sparse
        );
        self.k.attn.select_grid(self.gpu, name)?;
        self.rerecord_every()
    }

    /// KT3. Switch both the verify and flush grids between timed batches.
    #[cfg(feature = "kernel-tuning")]
    pub fn set_window_delta(&mut self, name: &str) -> Result<()> {
        self.k.gdn.select_delta(self.gpu, name)?;
        self.cmd_flush = None;
        self.rerecord_every()
    }

    /// Timing experiments (TODO K6): every recording from now on uses these mat-vec shapes, so one
    /// process can interleave shape configs. Shapes that change the lanes per row change result bits.
    pub fn set_mv_shapes(&mut self, shapes: crate::matvec::Shapes) -> Result<()> {
        if self.k.mv.shapes != shapes {
            shapes.check();
            self.k.mv.shapes = shapes;
            self.rerecord_every()?;
        }
        Ok(())
    }

    /// The mat-vec shapes of the recordings ([`Decoder::set_mv_shapes`]).
    pub fn mv_shapes(&self) -> crate::matvec::Shapes {
        self.k.mv.shapes
    }

    /// Timing experiments (TODO K5): every recording from now on uses this form and shape of the fused
    /// mixer kernels (the same bits in every form).
    pub fn set_hc_shape(&mut self, shape: crate::hc::HcShape) -> Result<()> {
        if self.k.hcf.shape != shape {
            shape.check();
            self.k.hcf.shape = shape;
            self.rerecord_every()?;
        }
        Ok(())
    }

    /// The fused mixer's form and shape of the recordings ([`Decoder::set_hc_shape`]).
    pub fn hc_shape(&self) -> crate::hc::HcShape {
        self.k.hcf.shape
    }

    /// MTP cache cells through the whole attention (`true`, before TODO Q3) or the cache append only
    /// (`false`, the default; `MTP_FULL_CELL=1` starts with `true`). The cells are the same either way.
    pub fn set_mtp_full_cell(&mut self, full: bool) {
        if self.mtp_full_cell != full {
            self.mtp_full_cell = full;
            self.cmd_draft.clear();
            self.seats_stale();
        }
    }

    /// Whether the recordings include kernel family `f` ([`Decoder::set_skip`]).
    pub(super) fn records(&self, f: &str) -> bool {
        !self.skip.split(',').any(|x| x == f)
    }

    /// Drops every recorded command buffer of the decoder's sequence and records the step again
    /// (after something of that sequence changed: its kernel forms, its host blocks).
    pub(super) fn rerecord_all(&mut self) -> Result<()> {
        self.cmd_mtp = None;
        self.cmd_win = [None, None, None, None];
        self.cmd_winq = [None, None, None, None];
        self.cmd_win_split = [None, None, None, None];
        self.cmd_winq_split = [None, None, None, None];
        if let Some(wide) = &mut self.wide {
            wide.invalidate();
        }
        if let Some(sp) = &mut self.split {
            sp.cmds.clear();
            sp.drafts.clear();
        }
        if let Some(p) = &mut self.pair {
            p.drop_cmds();
        }
        self.pair_idle.clear();
        self.elog_clear_cmds();
        self.cmd_draft.clear();
        self.rerecord()
    }

    /// [`Decoder::rerecord_all`] after a change every resident sequence's recordings depend on.
    pub(super) fn rerecord_every(&mut self) -> Result<()> {
        self.seats_stale();
        self.rerecord_all()
    }

    /// Debug: from now on every step also copies the residual after each layer and each attention
    /// layer's selected indexer blocks to a side buffer (read with [`Decoder::snapshots`]).
    pub fn enable_snapshots(&mut self) -> Result<()> {
        if self.snap.is_none() {
            self.snap = Some(self.gpu.buffer(Heap::Device, SNAP_BYTES)?);
            self.seats_stale();
            self.rerecord()?;
        }
        Ok(())
    }

    /// Debug: residual after each of the 40 layers, and per attention layer the selected blocks
    /// (ascending; all blocks when there are at most 512) and the indexer queries of the last step.
    pub fn snapshots(&self) -> Result<Snapshots> {
        let sn = self.snap.as_ref().expect("snapshots not enabled");
        let mut b = vec![0u8; SNAP_BYTES as usize];
        self.gpu.download(sn, 0, &mut b)?;
        let f = |o: usize, n: usize| -> Vec<u32> {
            b[o..o + 4 * n]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let res = (0..N_LAYER)
            .map(|il| {
                f(il * 32768, 8192)
                    .into_iter()
                    .map(f32::from_bits)
                    .collect()
            })
            .collect();
        let sel = (0..10)
            .map(|a| {
                let o = (SNAP_SEL + a as u64 * SNAP_SEL_BYTES) as usize;
                let n = f(o + 2048, 1)[0] as usize;
                f(o, n)
            })
            .collect();
        let iq = (0..10)
            .map(|a| {
                f((SNAP_IQ + a as u64 * SNAP_IQ_BYTES) as usize, 512)
                    .into_iter()
                    .map(f32::from_bits)
                    .collect()
            })
            .collect();
        Ok(Snapshots { res, sel, iq })
    }

    /// Debug (TODO T3): per cache with a slot cache, the slots `attn_promote` has given out since the
    /// maps were last emptied (more than the slots a cache has: blocks have lost theirs).
    pub fn slot_hands(&self) -> Result<Vec<u32>> {
        (self.slotbufs.iter())
            .map(|b| {
                let mut w = [0u8; 4];
                self.gpu.download(b, 0, &mut w)?;
                Ok(u32::from_le_bytes(w))
            })
            .collect()
    }

    /// (dispatches, barriers) per step.
    pub fn launches(&self) -> (usize, usize) {
        let c = self.cmd.as_ref().unwrap();
        (c.dispatches(), c.barriers())
    }

    /// (dispatches, barriers) of the recorded verify window of `cols` columns, if it was recorded.
    pub fn window_launches(&self, cols: usize) -> Option<(usize, usize)> {
        if cols > MAX_COLS {
            let c = self
                .wide
                .as_ref()?
                .windows
                .get(cols - MAX_COLS - 1)?
                .as_ref()?;
            return Some((c.dispatches(), c.barriers()));
        }
        if let Some((c, _)) = self.cmd_win.get(cols.checked_sub(1)?)?.as_ref() {
            return Some((c.dispatches(), c.barriers()));
        }
        // With a MoE cache the window records as split chunks (window.rs): sum over them.
        let (split, _) = self.cmd_win_split.get(cols.checked_sub(1)?)?.as_ref()?;
        Some((
            split.chunks.iter().map(|c| c.dispatches()).sum(),
            split.chunks.iter().map(|c| c.barriers()).sum(),
        ))
    }
    /// Enables host-side phase timers of the verify window path: `tier_before`, the per-layer expert
    /// `ensure`s and the per-chunk `gpu.run`s. Off by default; `round_profile` reads them with
    /// [`Decoder::phase_us`].
    pub fn set_phases(&mut self, on: bool) {
        self.phases_on = on;
        if on {
            self.ph_tier.clear();
            self.ph_ensure.clear();
            self.ph_run.clear();
        }
    }

    /// (tier_before, ensure, chunk runs) host µs per call, in call order.
    pub fn phase_us(&self) -> (&[f64], &[f64], &[f64]) {
        (&self.ph_tier, &self.ph_ensure, &self.ph_run)
    }
}

impl Decoder<'_> {
    /// See [`HostTimes`].
    pub fn host_times(&self) -> HostTimes {
        self.host
    }

    /// The device's [`gpu::HostClock`] (all submissions, not only this decoder's).
    pub fn gpu_clock(&self) -> gpu::HostClock {
        self.gpu.clock()
    }
}
