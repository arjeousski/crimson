//! Recording and running a prefill chunk.

use super::*;

/// Debug: PF_LAYERS = number of trunk layers to run (the last combine still happens).
fn trunk_layers() -> usize {
    std::env::var("PF_LAYERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(N_LAYER)
}

impl<'g> Decoder<'g> {
    /// Adds a sublayer's output, weighted by its inject logits, to the residual of the chunk's `n` tokens.
    pub(super) fn pf_combine(&self, r: &mut Recorder<'g>, pf: &Prefill, n: u32, c: Combine) {
        r.dispatch(
            &pf.comb,
            [32, n, 1],
            &CombArgs {
                res: pf.a.res,
                outv: c.out,
                inj: c.inj,
            },
        )
    }

    pub(super) fn pf_hidden_before(&self, r: &mut Recorder<'g>, pf: &Prefill) {
        // the hidden row of the position before the chunk, before anything overwrites it
        let dst = pf.a.hc - pf.buf.addr;
        match self.h_src {
            HSrc::Zero => r.fill(&pf.buf, dst, 8192 * 4, 0),
            HSrc::Plain { .. } => {
                let sc = &self.scratch.buffer;
                r.copy(sc, self.res_final - sc.addr, &pf.buf, dst, 8192 * 4)
            }
            HSrc::Chunk { .. } => {
                let src = self.pf_last.1 + (self.pf_last.0 as u64 - 1) * 8192 * 4;
                r.copy(&pf.buf, src - pf.buf.addr, &pf.buf, dst, 8192 * 4)
            }
            _ => unreachable!("checked by prefill()"),
        }
    }

    /// Records the trunk for a chunk of `n` tokens at `pos0`, of which the first `nr` are real and the
    /// rest padding to a multiple of 64 (they are computed, but leave nothing behind: only the real
    /// tokens write cells, state, windows and histories, and nothing a real token reads depends on a
    /// later one). Returns the commands and the address of the residual `h_nextn` [n][8192].
    fn record_prefill(
        &self,
        pf: &mut Prefill,
        n: u32,
        nr: u32,
        pos0: u32,
        mtp: bool,
    ) -> Result<(Commands<'g>, u64)> {
        pf.stage_samples = pf.stage_samples.map(|_| 0);
        let a = &pf.a;
        let n_layers = trunk_layers();
        let mode = rf::selected(pos0, self.kv_hot())?;
        let mut r: Recorder<'g> = if self.kv_trace() {
            self.kv_recorder(pos0)?
        } else if let Some(detail) = mode {
            if self.timed || profile::enabled() || (detail && (pf.exact || n_layers < N_LAYER)) {
                return Err(gpu::Error::Missing(
                    "PF_RF conflicts with another timer or incomplete detail input".into(),
                ));
            }
            self.gpu.record_roofline(detail)?
        } else if profile::enabled() && !self.timed {
            self.gpu.record_sections()?
        } else if self.span && !self.timed {
            self.gpu.record_span()?
        } else {
            self.gpu.record(self.timed)?
        };
        r.cat = gpu::DmaCat::Prefill; // XT39 ledger
        let mut m = 0usize;
        let mut pending: Option<Combine> = None;
        if mtp {
            r.phase("mtp");
            self.pf_hidden_before(&mut r, pf);
            r.barrier();
        }
        r.phase("embed");
        r.dispatch(
            &self.k.ple.embed,
            [8, n, 1],
            &EmbedArgs {
                step: a.step,
                emb: self.ple.emb,
                res: a.res,
            },
        );
        r.barrier();
        if pf.img_on {
            pf.img.as_ref().unwrap().record_embed(&mut r, n, a.res);
            r.barrier();
        }
        for (il, l) in self.layers.iter().enumerate().take(n_layers) {
            r.rf_layer(il as i32);
            if il == 1 {
                r.phase("rest");
                self.pf_combine(&mut r, pf, n, pending.take().unwrap());
                r.barrier();
                r.phase("ple");
                self.pf_ple(&mut r, pf, a.res, n, nr);
                r.barrier();
                if r.rf_detail() {
                    rf::finish_first(&mut r, pf, nr);
                }
            }
            for side in 0..2 {
                let mw = if side == 0 { &l.hc_attn } else { &l.hc_ffn };
                r.phase("mixer");
                self.pf_mixer(&mut r, pf, mw, n, a.res, pending, a.inj[m % 2]);
                r.barrier();
                if side == 0 {
                    match &l.mixer {
                        Mixer::Gdn(w, st) => self.pf_gdn(&mut r, pf, w, *st, n, nr),
                        Mixer::Attn(w, c) => {
                            if self.pf_attn(&mut r, pf, w, c, n, nr, pos0, il / 4) {
                                pf.stage_samples = Some(il / 4 + 1);
                            }
                        }
                    }
                } else {
                    self.pf_moe(&mut r, pf, &l.moe, n, nr);
                    if r.rf_detail() {
                        rf::capture_ids(&mut r, pf, il, nr);
                    }
                }
                r.barrier();
                pending = Some(Combine {
                    out: a.out,
                    inj: a.inj[m % 2],
                });
                m += 1;
            }
        }
        // the final mixer's output (the LM head's input) is not needed: only its combine, which leaves
        // h_nextn of every token in the residual
        r.rf_layer(-1);
        r.phase("rest");
        self.pf_combine(&mut r, pf, n, pending.unwrap());
        if mtp {
            r.barrier();
            r.phase("mtp");
            self.pf_mtp(&mut r, pf, n, nr, a.res);
        }
        r.barrier_host();
        Ok((r.finish()?, a.res))
    }

    fn run_prefill_ring(
        &self,
        pf: &mut Prefill,
        n: u32,
        nr: u32,
        pos0: u32,
        mtp: bool,
        n_ring: usize,
    ) -> Result<(Option<gpu::Timings>, u64)> {
        let mc = self.moe_cache.as_ref().unwrap();
        let a = &pf.a;
        let n_layers = std::env::var("PF_LAYERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(N_LAYER);
        let spilled: Vec<usize> = mc
            .spilled
            .iter()
            .copied()
            .filter(|&il| il < n_layers)
            .collect();
        if spilled.is_empty() {
            let (cmd, res) = self.record_prefill(pf, n, nr, pos0, mtp)?;
            return Ok((self.gpu.run(&cmd)?, res));
        }

        let mut compute_chunks = Vec::with_capacity(spilled.len() + 1);
        let mut r = self.gpu.record(false)?;
        r.cat = gpu::DmaCat::Prefill; // XT39 ledger
        let mut m = 0usize;
        let mut pending: Option<Combine> = None;
        let combine = |r: &mut Recorder<'g>, res: u64, c: Combine| {
            r.dispatch(
                &pf.comb,
                [32, n, 1],
                &CombArgs {
                    res,
                    outv: c.out,
                    inj: c.inj,
                },
            )
        };
        if mtp {
            let dst = a.hc - pf.buf.addr;
            match self.h_src {
                HSrc::Zero => r.fill(&pf.buf, dst, 8192 * 4, 0),
                HSrc::Plain { .. } => {
                    let sc = &self.scratch.buffer;
                    r.copy(sc, self.res_final - sc.addr, &pf.buf, dst, 8192 * 4)
                }
                HSrc::Chunk { .. } => {
                    let src = self.pf_last.1 + (self.pf_last.0 as u64 - 1) * 8192 * 4;
                    r.copy(&pf.buf, src - pf.buf.addr, &pf.buf, dst, 8192 * 4)
                }
                _ => unreachable!("checked by prefill()"),
            }
            r.barrier();
        }
        r.dispatch(
            &self.k.ple.embed,
            [8, n, 1],
            &EmbedArgs {
                step: pf.pstep.addr,
                emb: self.ple.emb,
                res: a.res,
            },
        );
        r.barrier();
        if pf.img_on {
            pf.img.as_ref().unwrap().record_embed(&mut r, n, a.res);
            r.barrier();
        }
        // XT42: finer ring-copy gating — default ON since 2026-12-11; `MOE_SEM_FINE=0` opts out.
        let fine = !std::env::var("MOE_SEM_FINE").is_ok_and(|x| x == "0");
        let mut sp_idx = 0usize;
        for (il, l) in self.layers.iter().enumerate().take(n_layers) {
            if il == 1 {
                combine(&mut r, a.res, pending.take().unwrap());
                r.barrier();
                self.pf_ple(&mut r, pf, a.res, n, nr);
                r.barrier();
            }
            for side in 0..2 {
                let mw = if side == 0 { &l.hc_attn } else { &l.hc_ffn };
                self.pf_mixer(&mut r, pf, mw, n, a.res, pending, a.inj[m % 2]);
                r.barrier();
                if side == 0 {
                    match &l.mixer {
                        Mixer::Gdn(w, st) => self.pf_gdn(&mut r, pf, w, *st, n, nr),
                        Mixer::Attn(w, c) => {
                            if self.pf_attn(&mut r, pf, w, c, n, nr, pos0, il / 4) {
                                pf.stage_samples = Some(il / 4 + 1);
                            }
                        }
                    }
                } else if sp_idx < spilled.len() && spilled[sp_idx] == il {
                    compute_chunks.push(r.finish()?);
                    r = self.gpu.record(false)?;
                    r.cat = gpu::DmaCat::Prefill; // XT39 ledger
                    let ring_w = mc.ring_moe_w(il, sp_idx % n_ring, &l.moe);
                    self.pf_moe(&mut r, pf, &ring_w, n, nr);
                    // XT31 harvest: snapshot this layer's routing ids into the accumulator before
                    // a later layer's route kernel reuses the fam region. Barrier first so the copy
                    // sees the route kernel's storage writes; real tokens only (padding rows repeat
                    // the last token and would skew the profile). No-op without `MOE_PRELOAD=1`.
                    if let Some(acc) = mc.ids_acc.as_ref() {
                        let (s, _) = moe_s(a.fam, pf_max() as u64, a.wbig, pf.exp_split);
                        r.barrier();
                        r.copy_raw(
                            pf.buf.buf,
                            s.ids - pf.buf.addr,
                            acc.buf,
                            sp_idx as u64 * mc.ids_acc_stride,
                            nr as u64 * 8 * 4,
                        );
                    }
                    sp_idx += 1;
                    if fine {
                        // XT42: close right after the slot's last read (this moe) so its
                        // signal frees the next copy into this ring slot one segment earlier.
                        compute_chunks.push(r.finish()?);
                        r = self.gpu.record(false)?;
                        r.cat = gpu::DmaCat::Prefill; // XT39 ledger
                    }
                } else {
                    self.pf_moe(&mut r, pf, &l.moe, n, nr);
                }
                r.barrier();
                pending = Some(Combine {
                    out: a.out,
                    inj: a.inj[m % 2],
                });
                m += 1;
            }
        }
        combine(&mut r, a.res, pending.unwrap());
        if mtp {
            r.barrier();
            self.pf_mtp(&mut r, pf, n, nr, a.res);
        }
        r.barrier_host();
        compute_chunks.push(r.finish()?);

        assert!(
            !fine || compute_chunks.len() == 2 * spilled.len() + 1,
            "XT42 fine gating expects 2*S+1 compute chunks"
        );
        let mut dma_chunks = Vec::with_capacity(spilled.len());
        for (k, &il) in spilled.iter().enumerate() {
            let mut dr = self.gpu.record(false)?;
            dr.cat = gpu::DmaCat::Moe; // XT39: ring-ahead weight streaming is MoE DMA
            mc.record_ring_copy(&mut dr, il, k % n_ring);
            dma_chunks.push(dr.finish()?);
        }

        let dma_sem = self.gpu.timeline_semaphore(0)?;
        let comp_sem = self.gpu.timeline_semaphore(0)?;
        let res = (|| -> Result<()> {
            self.gpu
                .submit_async(&dma_chunks[0], true, None, Some((dma_sem, 1)))?;
            self.gpu
                .submit_async(&compute_chunks[0], false, None, Some((comp_sem, 1)))?;
            for k in 0..spilled.len() {
                if k + 1 < spilled.len() {
                    let wait = if k + 1 >= n_ring {
                        // XT42 fine gating: the previous holder's moe chunk signals at
                        // 2*prev+2; coarse mode keeps the whole-chunk signal (prev+2).
                        let prev = (k + 1 - n_ring) as u64;
                        Some((comp_sem, if fine { 2 * prev + 2 } else { prev + 2 }))
                    } else {
                        None
                    };
                    self.gpu.submit_async(
                        &dma_chunks[k + 1],
                        true,
                        wait,
                        Some((dma_sem, (k + 2) as u64)),
                    )?;
                }
                if fine {
                    // XT42: spill k's moe is its own chunk (index 1+2k), gated on its
                    // copy; the following segment needs no ring wait.
                    self.gpu.submit_async(
                        &compute_chunks[1 + 2 * k],
                        false,
                        Some((dma_sem, (k + 1) as u64)),
                        Some((comp_sem, (2 * k + 2) as u64)),
                    )?;
                    self.gpu.submit_async(
                        &compute_chunks[2 + 2 * k],
                        false,
                        None,
                        Some((comp_sem, (2 * k + 3) as u64)),
                    )?;
                } else {
                    self.gpu.submit_async(
                        &compute_chunks[k + 1],
                        false,
                        Some((dma_sem, (k + 1) as u64)),
                        Some((comp_sem, (k + 2) as u64)),
                    )?;
                }
            }
            let final_comp = if fine {
                2 * spilled.len() + 1
            } else {
                spilled.len() + 1
            };
            self.gpu.wait_semaphore(comp_sem, final_comp as u64)
        })();
        if res.is_err() {
            self.gpu.wait_idle();
        }
        self.gpu.destroy_semaphore(dma_sem);
        self.gpu.destroy_semaphore(comp_sem);
        res?;
        Ok((None, a.res))
    }

    /// XT31 (`MOE_PRELOAD=1`): the prompt is fully prefilled — bulk-DMA the top-K profiled experts
    /// of each non-resident spilled layer into pool slots so decode starts warm. Also runs the
    /// XT77b request-end pin registration (`MOE_PIN_EXT=2`, gated inside `register_extras`) — same
    /// "warm MoE state before rounds" slot in the generate loop. No-op without either gate; called
    /// by the generate loop between prefill and decoding.
    pub fn moe_preload(&mut self) -> Result<()> {
        if let Some(mc) = self.moe_cache.as_mut() {
            mc.preload(self.gpu)?;
            crate::moe_static_pin::register_extras(mc, self.gpu);
            crate::moe_dynamic_pin::repin(mc, self.gpu);
        }
        Ok(())
    }

    /// Prefill (TODO 7.1): decodes the prompt tokens `toks` (1 ..= [`pf_max`]) at positions `pos ..` in
    /// one chunk, or up to [`pf_batch`] of them in an expert batch (`batch.rs`); nothing is sampled. The chunk runs padded to a multiple of 64 tokens (the padding
    /// leaves no trace, but its positions must lie inside the context: [`Decoder::prefill_fits`]). `ples` = their gathered PLE embeddings (2048
    /// floats each). Afterwards the sequence state (attention caches, GDN states, conv windows, PLE
    /// history) stands after the last token, as after that many quiet steps, up to the f16 GEMM noise.
    ///
    /// `mtp`: also write the MTP cache cells of the chunk's positions, so that [`Decoder::draft`] can
    /// follow; needs [`Decoder::prefill_ready`]. Without it the MTP cache is left behind (plain decoding).
    pub fn prefill(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
        mtp: bool,
    ) -> Result<Option<gpu::Timings>> {
        self.prefill_cells(toks, pos, ples, mtp, &[])
    }

    /// [`Decoder::prefill`] of a chunk with image cells (TODO V6): `images` = (first column, embedding
    /// rows `[k][2048]`) for runs of columns whose token is `<|image_pad|>`; the rows stand in for the token
    /// embedding in the trunk and in the MTP input. Needs a decoder built with vision.
    pub fn prefill_cells(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
        mtp: bool,
        images: &[(usize, &[f32])],
    ) -> Result<Option<gpu::Timings>> {
        if gpu::window_prefill() {
            return Err(gpu::Error::Missing(
                "bulk prefill disabled, use text generation with quiet windows".into(),
            ));
        }
        self.restore_experts()?;
        let run = self.prefill_run(toks, pos, ples, mtp, images);
        if run.is_err() {
            self.discard_ahead();
        } else {
            self.ahead.clear();
        }
        run
    }

    fn prefill_run(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
        mtp: bool,
        images: &[(usize, &[f32])],
    ) -> Result<Option<gpu::Timings>> {
        assert!(
            images.is_empty() || self.vision(),
            "decoder built without vision"
        );
        assert!(
            !mtp || self.prefill_ready(pos),
            "MTP cache not level with position {pos}"
        );
        let nr = toks.len() as u32;
        assert!((1..=pf_batch()).contains(&nr), "chunk of {nr} tokens");
        let batch = nr > pf_max();
        assert!(
            !batch || images.is_empty() && self.pf_sel.is_none(),
            "a batch takes neither images nor the selection dump"
        );
        let n = nr.next_multiple_of(64);
        assert!(
            n <= EXACT_MAX || !std::env::var("PF_EXACT").is_ok_and(|v| v == "1"),
            "exact mode takes chunks of {EXACT_MAX}"
        );
        assert!(
            pos as u64 + n as u64 <= self.ctx as u64,
            "chunk beyond the context"
        );
        assert_eq!(ples.len(), toks.len() * 2048);
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        // Prefill writes cells whose page identity the store doesn't know:
        // the resident-prefix skip must not trust prior seated pages.
        self.seated_pages.clear();
        if crate::moe_cache::unify_arena() {
            eprintln!("PFCHUNK pos={pos} nr={nr} mtp={mtp}");
        }
        // XT29: prefill compute (and the vision-tower borrow) clobber the scratch — drop cached
        // extension experts and force the deep-KV plane maps to rebuild before anything reads them.
        self.invalidate_scratch_caches()?;
        let (t0, acc0) = (trace::mono(), self.trace);
        self.flush()?;
        let t_flush = trace::mono();
        self.tier_before(tier::TRUNK, pos, n)?;
        if mtp {
            self.tier_before(tier::MTP, pos, n)?;
        }
        let mut pf_fresh = false;
        let mut pf = match self.pf.take() {
            Some(p) => p,
            None => {
                pf_fresh = true;
                Box::new(Prefill::new(
                    self.gpu,
                    self.ctx,
                    self.kv_hot().unwrap_or(0),
                    self.moe_cache.as_ref(),
                )?)
            }
        };
        if pf_fresh {
            // XT29: a scratch created here (the server path creates it at load) extends the pool.
            self.attach_scratch_pool(&pf)?;
        }
        pf.img_on = !images.is_empty();
        if pf.img_on {
            if pf.img.is_none() {
                match image::PfImg::new(self.gpu) {
                    Ok(img) => pf.img = Some(img),
                    Err(e) => {
                        self.pf = Some(pf);
                        return Err(e);
                    }
                }
            }
            pf.img.as_mut().unwrap().stage(n, images);
        }
        let upload = trace::rf_gather().then(trace::mono);
        pf.stage_text(toks, pos, n, ples);
        let t_rec = trace::mono();
        let mut clock = self.gpu.clock();
        let mut rec_s = 0.0;
        let run = if batch {
            self.run_batch(&mut pf, nr, pos, mtp)
                .map(|(timing, res)| (timing, res, None))
        } else if let Some(mc) = self.moe_cache.as_ref() {
            let (_, n_ring) = mc.prefill_ring_info();
            if n_ring >= 1 && !mc.spilled.is_empty() {
                // XT30 ring path records and submits internally; rec_s then covers the whole chunk.
                let r = self.run_prefill_ring(&mut pf, n, nr, pos, mtp, n_ring);
                (rec_s, clock) = (trace::mono() - t_rec, self.gpu.clock());
                r.map(|(timing, res)| (timing, res, None))
            } else {
                let rec = self.record_prefill(&mut pf, n, nr, pos, mtp);
                (rec_s, clock) = (trace::mono() - t_rec, self.gpu.clock());
                rec.and_then(|(mut cmd, res)| {
                    let t = if self.kv_trace() {
                        self.kv_submit(&mut cmd, &pf, pos, 0, nr, t_rec)?
                    } else {
                        self.gpu.run(&cmd)?
                    };
                    Ok((t, res, cmd.take_roofline()))
                })
            }
        } else {
            let rec = self.record_prefill(&mut pf, n, nr, pos, mtp);
            (rec_s, clock) = (trace::mono() - t_rec, self.gpu.clock());
            rec.and_then(|(mut cmd, res)| {
                let t = if self.kv_trace() {
                    self.kv_submit(&mut cmd, &pf, pos, 0, nr, t_rec)?
                } else {
                    self.gpu.run(&cmd)?
                };
                Ok((t, res, cmd.take_roofline()))
            })
        };
        self.pf = Some(pf);
        if trace::on() {
            let (c, a) = (self.gpu.clock() - clock, self.trace);
            let form = match self.kv_hot() {
                None => "plain",
                Some(_) if self.k.attn.shallow() => "shallow",
                Some(_) => "ring",
            };
            let mut f = format!(
                "pos={pos} n={nr} pad={n} form={form} mtp={} flush={:.2} tier={:.2} refill={} mirror={} \
                 flip={:.2} rec={:.2} submit={:.2} wait={:.2}",
                mtp as u8,
                (t_flush - t0) * 1e3,
                (a.tier_s - acc0.tier_s) * 1e3,
                a.refill - acc0.refill,
                a.mirror - acc0.mirror,
                (a.flip_s - acc0.flip_s) * 1e3,
                rec_s * 1e3,
                c.submit_s * 1e3,
                c.wait_s * 1e3,
            );
            if run.is_ok() {
                self.trace_stage(&mut f)?;
            }
            trace::emit("chunk", t0, &f, (trace::mono() - t0 - c.wait_s) * 1e3);
        }
        let (t, res, rf) = run?;
        if let Some(mc) = self.moe_cache.as_mut() {
            let (_, n_ring) = mc.prefill_ring_info();
            if n_ring >= 1 && !mc.spilled.is_empty() {
                // XT31: fold this chunk's harvested ids into the profile (no-op without the gate).
                // Rows = PF_LAYERS-filtered spilled count, mirroring run_prefill_ring's copies;
                // 0 when the ring path fell back to record_prefill (nothing was copied).
                let n_layers = trunk_layers();
                let rows = mc.spilled.iter().filter(|&&il| il < n_layers).count();
                mc.harvest_fold(nr, rows);
                crate::moe_static_pin::reset_and_register(mc, self.gpu);
            }
        }
        if stage_stats::enabled() {
            self.emit_stage_stats(pos, nr)?;
        }
        if profile::enabled()
            && let Some(timing) = &t
        {
            profile::emit(timing, pos, nr);
        }
        if let (Some(rf), Some(timing)) = (rf.as_deref(), t.as_ref()) {
            let stamps = (self.gpu.clock() - clock).stamps_s;
            self.rf_emit(pos, nr, rf, timing, stamps, t_rec - upload.unwrap_or(t_rec))?;
        }
        self.pf_last = (nr, res);
        if mtp {
            self.mtp_pos = pos + nr;
            self.h_src = HSrc::Chunk { next: pos + nr };
        } else {
            self.h_src = HSrc::Lost;
        }
        Ok(t)
    }

    /// Whether a chunk of `n` tokens at `pos` fits: its padding to 64 tokens must end inside the context.
    pub fn prefill_fits(&self, pos: u32, n: u32) -> bool {
        !gpu::window_prefill()
            && (1..=pf_batch()).contains(&n)
            && (n <= pf_max() || self.pf_sel.is_none())
            && pos as u64 + n.next_multiple_of(64) as u64 <= self.ctx as u64
    }

    /// Whether a chunk with MTP cells can start at `pos`: the hidden row of `pos - 1` is at hand (empty
    /// sequence, a plain step or a chunk came last) and the MTP cache holds exactly the cells before `pos`.
    pub fn prefill_ready(&self, pos: u32) -> bool {
        self.awaiting == 0
            && self.commit == 0
            && self.step_first != Some(pos)
            && self.mtp_pos == pos
            && match self.h_src {
                HSrc::Zero => pos == 0,
                HSrc::Plain { next } | HSrc::Chunk { next } => next == pos,
                _ => false,
            }
    }

    /// Reads `h_nextn` [8192] of token `col` of the last prefill chunk.
    pub fn prefill_residual(&self, col: u32) -> Result<Vec<f32>> {
        let pf = self.pf.as_ref().expect("no prefill yet");
        assert!(col < self.pf_last.0);
        let mut b = vec![0u8; 8192 * 4];
        self.gpu.download(
            &pf.buf,
            self.pf_last.1 + col as u64 * 8192 * 4 - pf.buf.addr,
            &mut b,
        )?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Allocates the prefill scratch before the first chunk: a server's VRAM use is then fixed once it is loaded, and a card without room for
    /// it fails the load (`OutOfBudget`) instead of the first long prompt.
    pub fn prefill_alloc(&mut self) -> Result<()> {
        if gpu::window_prefill() {
            return Err(gpu::Error::Missing(
                "bulk prefill disabled, use text generation with quiet windows".into(),
            ));
        }
        if self.pf.is_none() {
            let pf = Box::new(Prefill::new(
                self.gpu,
                self.ctx,
                self.kv_hot().unwrap_or(0),
                self.moe_cache.as_ref(),
            )?);
            self.attach_scratch_pool(&pf)?;
            self.pf = Some(pf);
        }
        Ok(())
    }

    /// XT29 experiment (`MOE_SCRATCH_POOL=1`): borrow the prefill scratch as expert-slot extension
    /// and deep-KV plane home. The leading window `[0, res_off)` hosts extension slots — the xn /
    /// partials working regions are idle between prefills, and the vision tower already treats the
    /// whole scratch as borrowable; the scratch tail hosts the KV slot planes; the residual region
    /// stays reserved because the `HSrc::Chunk` rows in it are read by `draft()` during decode —
    /// except under XT37 (default ON; opt out with `MOE_EXT_C=0`), where it becomes extension window C (fill-order
    /// safety: C indices are reached only after pool+A+B, long after the round-1 handoff).
    fn attach_scratch_pool(&mut self, pf: &Prefill) -> Result<()> {
        if !crate::moe_cache::scratch_pool() {
            return Ok(());
        }
        let res_off = pf.a.res - pf.buf.addr;
        // XT29 v2 window B: the gap between the residual region and the planes tail is dead during
        // decode (head of the fam region) — a second extension range. `attach_windows` requires A's offset
        // slot-aligned (0 here) and rounds B's start UP to the next slot multiple (XT33); in the
        // infeasible path `scratch_planes_total == 0`, so B runs to the scratch end (the planes
        // live in the pool tail there).
        let plan = Self::prefill_plan(self.ctx, pf_max());
        let mut res_sz = 0u64;
        for (name, sz) in &plan.regions {
            if name.contains("residual") {
                res_sz = *sz;
                break;
            }
        }
        let planes_start = pf.buf.size.saturating_sub(self.scratch_planes_total);
        let mut mc = self.moe_cache.take();
        let attached = mc.as_ref().is_some_and(|m| m.ext_attached());
        if !attached && let Some(mc) = mc.as_mut() {
            mc.attach_windows(
                self.gpu,
                &pf.buf,
                0,
                res_off,
                res_off + res_sz,
                planes_start.saturating_sub(res_off + res_sz),
            );
        }
        self.moe_cache = mc;
        if attached || self.scratch_planes_total == 0 {
            return Ok(());
        }
        // Deep-KV planes move to the scratch tail: re-base every cache and re-record, since the
        // attention commands were recorded against the pool-tail bases (or none).
        let base = pf.buf.addr + pf.buf.size - self.scratch_planes_total;
        let mut idx = 0u64;
        for l in &mut self.layers {
            if let Mixer::Attn(_, ref mut c) = l.mixer {
                c.slot_planes = base + idx * self.scratch_planes_per;
                idx += 1;
            }
        }
        self.mtp.cache.slot_planes = base + idx * self.scratch_planes_per;
        self.rerecord_all()?;
        Ok(())
    }

    /// XT29: prefill compute and the vision-tower borrow clobber the scratch, so cached experts in
    /// the extension are dropped and the deep-KV plane maps are forced to rebuild on the next
    /// `tier_before` (`slot_top = [u32::MAX; 2]` is the existing `tier_replaced` trick). The MTP
    /// group's `slots_clear` rides its own `tier_before(MTP)` (prefill with mtp, or draft entry) —
    /// implicit but covered: both fire before any decode reads the maps.
    pub(in crate::decode) fn invalidate_scratch_caches(&mut self) -> Result<()> {
        if !crate::moe_cache::scratch_pool() {
            return Ok(());
        }
        if let Some(mc) = self.moe_cache.as_mut() {
            mc.invalidate_ext();
        }
        self.slot_top = [u32::MAX; 2];
        Ok(())
    }
}
