//! The recorded decode step.

use super::*;

/// XT compliance: factored out of `record_split`'s return type (clippy::type_complexity).
type SplitOut<'g> = Result<(SplitCmds<'g>, Vec<(&'static str, usize)>, u64)>;

impl<'g> Decoder<'g> {
    pub(super) fn rerecord(&mut self) -> Result<()> {
        self.cmd = None;
        self.cmd_quiet = None;
        #[cfg(test)]
        if tests::FAIL_NEXT_RECORD.replace(false) {
            return Err(gpu::Error::DeviceLost("injected recording failure".into()));
        }
        self.cmd_split = None;
        self.cmd_quiet_split = None;
        if self.moe_cache.is_some() {
            let (sp, sec, res_final) = self.record_split(false)?;
            self.cmd_split = Some(sp);
            self.sections = sec;
            self.res_final = res_final;
        } else {
            let (c, sec, res_final) = self.record(false)?;
            self.cmd = Some(c);
            self.sections = sec;
            self.res_final = res_final;
        }
        Ok(())
    }

    /// (kernel family, first dispatch index) in recording order.
    pub fn sections(&self) -> &[(&'static str, usize)] {
        &self.sections
    }

    /// GPU time per kernel family of a timed step: (family, µs, dispatches), first-seen order.
    /// Each dispatch's time runs from the previous timestamp, so barrier waits count to the next kernel.
    pub fn families(&self, t: &gpu::Timings) -> Vec<(&'static str, f64, usize)> {
        let mut out: Vec<(&'static str, f64, usize)> = Vec::new();
        for (i, &(name, start)) in self.sections.iter().enumerate() {
            let end = self.sections.get(i + 1).map_or(t.each.len(), |s| s.1);
            let us: f64 = t.each[start..end].iter().map(|e| e.1).sum();
            match out.iter_mut().find(|e| e.0 == name) {
                Some(e) => {
                    e.1 += us;
                    e.2 += end - start;
                }
                None => out.push((name, us, end - start)),
            }
        }
        out
    }

    /// `quiet`: without the LM head and the sampler (prompt tokens whose prediction nobody reads).
    pub(super) fn record(&self, quiet: bool) -> Result<Recorded<'g>> {
        self.record_step(quiet, None)
    }

    // Some requests raw scores, None retains the normal sampling path.
    fn record_step(&self, quiet: bool, scores: Option<[u32; 2]>) -> Result<Recorded<'g>> {
        let (k, s) = (&self.k, &self.s);
        let step = self.step.addr;
        let base = self.scratch.buffer.addr;
        let mut sec: Vec<(&'static str, usize)> = Vec::new();
        let mut r: Recorder<'g> = if self.span && !self.timed {
            self.gpu.record_span()?
        } else {
            self.gpu.record(self.timed)?
        };
        macro_rules! mark {
            ($name:expr) => {
                sec.push(($name, r.dispatches()))
            };
        }
        // timing ablation ([`Decoder::set_skip`])
        let on = |f: &str| !(quiet && (f == "head" || f == "sampler")) && self.records(f);
        // residual after layer `il` (= after its ffn combine) → snapshot slot il
        let snap_res = |r: &mut Recorder<'g>, res: u64, il: usize| {
            if let Some(sn) = &self.snap {
                r.copy(
                    &self.scratch.buffer,
                    res - base,
                    sn,
                    il as u64 * 32768,
                    32768,
                );
                r.barrier();
            }
        };
        // `cur` = residual buffer in use; every fused mixer writes the other one. `m` counts mixers
        // (inject buffer m % 2); `pending` = the sublayer output not yet combined into the residual.
        let (mut cur, mut m) = (0usize, 0usize);
        let mut pending: Option<Combine> = None;
        let mut pending_layer: Option<usize> = None;
        mark!("embed");
        k.ple.record_embed(&mut r, &self.ple, step, s.res[cur]);
        r.barrier();
        for (il, l) in self.layers.iter().enumerate() {
            if il == 1 {
                // PLE reads the combined residual: combine layer 0's ffn output explicitly first
                let c = pending.take().unwrap();
                mark!("HC combines");
                k.hc.record_combine(&mut r, s.res[cur], c.out, c.inj);
                r.barrier();
                snap_res(&mut r, s.res[cur], 0);
                pending_layer = None;
                mark!("PLE (layer 1)");
                if on("ple") {
                    k.ple.record_ple(
                        &mut r,
                        &k.mv,
                        &self.ple,
                        &s.ple,
                        self.eps,
                        step + STEP_PLE,
                        self.ple_win,
                        s.res[cur],
                    );
                }
                r.barrier();
            }
            for side in 0..2 {
                let mw = if side == 0 { &l.hc_attn } else { &l.hc_ffn };
                mark!("HC mixers");
                if on("mixers") {
                    self.record_mixer(
                        &mut r,
                        false,
                        mw,
                        s.res[cur],
                        pending,
                        s.res[1 - cur],
                        s.mixed,
                        s.inj[m % 2],
                        1,
                    );
                }
                r.barrier();
                cur = 1 - cur;
                if let Some(pl) = pending_layer.take() {
                    snap_res(&mut r, s.res[cur], pl);
                }
                if side == 0 {
                    mark!(if is_attn(il) { "attention" } else { "GDN" });
                    match &l.mixer {
                        Mixer::Gdn(..) if !on("gdn") => {}
                        Mixer::Attn(..) if !on("attn") => {}
                        Mixer::Gdn(w, st) => k
                            .gdn
                            .record(&mut r, &k.mv, w, &s.gdn, self.eps, *st, s.mixed, s.out),
                        Mixer::Attn(w, c) => k.attn.record(
                            &mut r,
                            &k.mv,
                            w,
                            &s.attn,
                            c,
                            self.eps,
                            self.rope_base,
                            step,
                            s.mixed,
                            s.out,
                        ),
                    }
                    r.barrier();
                    #[cfg(feature = "qsa-trace")]
                    if let (Some(d), Mixer::Attn(..)) = (&self.qsa, &l.mixer) {
                        d.step(&mut r, &self.scratch.buffer, il / 4, &s.attn);
                    }
                    if let (Some(sn), Mixer::Attn(..)) = (&self.snap, &l.mixer) {
                        r.copy(
                            &self.scratch.buffer,
                            s.attn.sel - base,
                            sn,
                            SNAP_SEL + (il as u64 / 4) * SNAP_SEL_BYTES,
                            SNAP_SEL_BYTES,
                        );
                        r.copy(
                            &self.scratch.buffer,
                            s.attn.iq - base,
                            sn,
                            SNAP_IQ + (il as u64 / 4) * SNAP_IQ_BYTES,
                            SNAP_IQ_BYTES,
                        );
                        r.barrier();
                    }
                } else {
                    mark!("MoE");
                    let (routed, shared) = (on("moe") && on("routed"), on("moe") && on("shared"));
                    k.moe.record_parts(
                        &mut r, &k.mv, &l.moe, &s.moe, s.mixed, s.out, 1, routed, shared,
                    );
                    r.barrier();
                    pending_layer = Some(il);
                }
                pending = Some(Combine {
                    out: s.out,
                    inj: s.inj[m % 2],
                });
                m += 1;
            }
        }
        mark!("head (final mixer + LM head)");
        self.record_mixer(
            &mut r,
            false,
            &self.head.mixer,
            s.res[cur],
            pending,
            s.res[1 - cur],
            s.mixed,
            0,
            1,
        );
        r.barrier();
        cur = 1 - cur;
        snap_res(&mut r, s.res[cur], N_LAYER - 1);
        if on("head") {
            k.mv.record(
                &mut r,
                self.head.ty,
                self.head.w,
                2048,
                N_VOCAB,
                s.mixed,
                s.logits,
            );
        }
        r.barrier();
        mark!("sampler");
        if let Some(labels) = scores {
            for (i, id) in labels.into_iter().enumerate() {
                r.copy(
                    &self.scratch.buffer,
                    s.logits - base + 4 * u64::from(id),
                    &self.step,
                    STEP_OUT + 4 * i as u64,
                    4,
                );
            }
        } else if on("sampler") {
            k.smp.record(
                &mut r,
                s.logits,
                N_VOCAB,
                s.cand,
                step + STEP_PARAMS,
                step + STEP_OUT,
                true,
            );
        }
        r.barrier_host();
        Ok((r.finish()?, sec, s.res[cur]))
    }

    pub(super) fn record_split(&self, quiet: bool) -> SplitOut<'g> {
        let mc = self.moe_cache.as_ref().unwrap();
        let (k, s) = (&self.k, &self.s);
        let step = self.step.addr;
        let base = self.scratch.buffer.addr;
        let sec: Vec<(&'static str, usize)> = Vec::new();
        let mut chunks = Vec::with_capacity(mc.spilled.len() + 1);
        let mut split_layers = Vec::with_capacity(mc.spilled.len());
        let mut r: Recorder<'g> = if self.span && !self.timed {
            self.gpu.record_span()?
        } else {
            self.gpu.record(self.timed)?
        };
        let on = |f: &str| !(quiet && (f == "head" || f == "sampler")) && self.records(f);
        let snap_res = |r: &mut Recorder<'g>, res: u64, il: usize| {
            if let Some(sn) = &self.snap {
                r.copy(
                    &self.scratch.buffer,
                    res - base,
                    sn,
                    il as u64 * 32768,
                    32768,
                );
                r.barrier();
            }
        };
        let (mut cur, mut m) = (0usize, 0usize);
        let mut pending: Option<Combine> = None;
        let mut pending_layer: Option<usize> = None;
        k.ple.record_embed(&mut r, &self.ple, step, s.res[cur]);
        r.barrier();
        for (il, l) in self.layers.iter().enumerate() {
            if il == 1 {
                let c = pending.take().unwrap();
                k.hc.record_combine(&mut r, s.res[cur], c.out, c.inj);
                r.barrier();
                snap_res(&mut r, s.res[cur], 0);
                pending_layer = None;
                if on("ple") {
                    k.ple.record_ple(
                        &mut r,
                        &k.mv,
                        &self.ple,
                        &s.ple,
                        self.eps,
                        step + STEP_PLE,
                        self.ple_win,
                        s.res[cur],
                    );
                }
                r.barrier();
            }
            for side in 0..2 {
                let mw = if side == 0 { &l.hc_attn } else { &l.hc_ffn };
                if on("mixers") {
                    self.record_mixer(
                        &mut r,
                        false,
                        mw,
                        s.res[cur],
                        pending,
                        s.res[1 - cur],
                        s.mixed,
                        s.inj[m % 2],
                        1,
                    );
                }
                r.barrier();
                cur = 1 - cur;
                if let Some(pl) = pending_layer.take() {
                    snap_res(&mut r, s.res[cur], pl);
                }
                if side == 0 {
                    match &l.mixer {
                        Mixer::Gdn(..) if !on("gdn") => {}
                        Mixer::Attn(..) if !on("attn") => {}
                        Mixer::Gdn(w, st) => k
                            .gdn
                            .record(&mut r, &k.mv, w, &s.gdn, self.eps, *st, s.mixed, s.out),
                        Mixer::Attn(w, c) => k.attn.record(
                            &mut r,
                            &k.mv,
                            w,
                            &s.attn,
                            c,
                            self.eps,
                            self.rope_base,
                            step,
                            s.mixed,
                            s.out,
                        ),
                    }
                    r.barrier();
                    if let (Some(sn), Mixer::Attn(..)) = (&self.snap, &l.mixer) {
                        r.copy(
                            &self.scratch.buffer,
                            s.attn.sel - base,
                            sn,
                            SNAP_SEL + (il as u64 / 4) * SNAP_SEL_BYTES,
                            SNAP_SEL_BYTES,
                        );
                        r.barrier();
                    }
                } else {
                    let (routed, shared) = (on("moe") && on("routed"), on("moe") && on("shared"));
                    if mc.spilled.contains(&il) {
                        k.moe.record_route_and_shared(
                            &mut r, &k.mv, &l.moe, &s.moe, s.mixed, 1, routed, shared,
                        );
                        if crate::moe_cache::device_check() && self.seq_count() == 1 {
                            k.moe.record_check(
                                &mut r,
                                s.moe.ids,
                                mc.dev_map.as_ref().unwrap().addr,
                                mc.dev_freq.as_ref().unwrap().addr,
                                mc.dev_last.as_ref().unwrap().addr,
                                self.step.addr,
                                mc.dev_last_used.as_ref().unwrap().addr,
                                mc.dev_miss.as_ref().unwrap().addr,
                                il as u32,
                                8,
                                crate::moe_cache::freq_halflife(),
                            );
                            // Hybrid (XT72 v3.1): copy the miss list to host staging
                            // inside this chunk (like ids_bar always was) — the host
                            // then reads it from RAM after the fence, no extra sync.
                            r.barrier();
                            r.copy(
                                mc.dev_miss.as_ref().unwrap(),
                                0,
                                mc.stage_miss.as_ref().unwrap(),
                                0,
                                264,
                            );
                        } else {
                            r.copy(&self.scratch.buffer, s.moe.ids - base, &mc.ids_bar, 0, 32);
                            r.barrier_host();
                        }
                        chunks.push(r.finish()?);
                        split_layers.push(il);
                        r = if self.span && !self.timed {
                            self.gpu.record_span()?
                        } else {
                            self.gpu.record(self.timed)?
                        };
                        k.moe.record_routed_and_combine(
                            &mut r, &k.mv, &l.moe, &s.moe, s.mixed, s.out, 1, routed,
                        );
                    } else {
                        k.moe.record_parts(
                            &mut r, &k.mv, &l.moe, &s.moe, s.mixed, s.out, 1, routed, shared,
                        );
                    }
                    r.barrier();
                    pending_layer = Some(il);
                }
                pending = Some(Combine {
                    out: s.out,
                    inj: s.inj[m % 2],
                });
                m += 1;
            }
        }
        self.record_mixer(
            &mut r,
            false,
            &self.head.mixer,
            s.res[cur],
            pending,
            s.res[1 - cur],
            s.mixed,
            0,
            1,
        );
        r.barrier();
        cur = 1 - cur;
        snap_res(&mut r, s.res[cur], N_LAYER - 1);
        if on("head") {
            k.mv.record(
                &mut r,
                self.head.ty,
                self.head.w,
                2048,
                N_VOCAB,
                s.mixed,
                s.logits,
            );
        }
        r.barrier();
        if on("sampler") {
            k.smp.record(
                &mut r,
                s.logits,
                N_VOCAB,
                s.cand,
                step + STEP_PARAMS,
                step + STEP_OUT,
                true,
            );
        }
        r.barrier_host();
        chunks.push(r.finish()?);
        Ok((
            SplitCmds {
                chunks,
                layers: split_layers,
            },
            sec,
            s.res[cur],
        ))
    }

    pub(super) fn run_split(
        &mut self,
        split: &SplitCmds<'g>,
        cols: usize,
    ) -> Result<Option<gpu::Timings>> {
        let mut merged: Option<gpu::Timings> = None;
        let mut merge = |t: Option<gpu::Timings>| {
            if let Some(t) = t {
                match &mut merged {
                    None => merged = Some(t),
                    Some(m) => {
                        m.total_us += t.total_us;
                        m.each.extend(t.each);
                        m.barriers.extend(t.barriers);
                    }
                }
            }
        };
        if crate::moe_cache::device_check() && self.seq_count() == 1 {
            // v2: upload the slot map first if host mutations dirtied it since last sync.
            let gpu = self.gpu;
            let tick = self.step_tick as u32;
            self.moe_cache.as_mut().unwrap().sync_map(gpu, tick)?;
        }
        let tr = trace::on();
        let t0 = std::time::Instant::now();
        let seg0 = trace::mono();
        merge(self.gpu.run(&split.chunks[0])?);
        if self.phases_on {
            self.ph_run.push(1e6 * t0.elapsed().as_secs_f64());
        }
        if tr {
            trace::emit(
                "stepseg",
                seg0,
                &format!(
                    "layer={} seg=prologue cols={cols} i=0",
                    split.layers.first().copied().unwrap_or(usize::MAX)
                ),
                1e3 * t0.elapsed().as_secs_f64(),
            );
        }
        let n_ids = cols * 8;
        for (i, &il) in split.layers.iter().enumerate() {
            let seg_e = trace::mono();
            let t1 = std::time::Instant::now();
            if crate::moe_cache::device_check() && self.seq_count() == 1 {
                // XT71 v2: check kernel listed misses in the on-device miss buffer;
                // download it (400 B) and DMA only actual misses (empty on hit path).
                let gpu = self.gpu;
                let tick = self.step_tick as u32;
                let mc = self.moe_cache.as_mut().unwrap();
                let (misses, n_miss, n_uniq) = mc.dev_misses();
                mc.ensure_misses(gpu, il, &misses[..n_miss], n_uniq, tick)?;
            } else {
                self.moe_cache
                    .as_mut()
                    .unwrap()
                    .ensure(self.gpu, il, n_ids)?;
            }
            if self.phases_on {
                self.ph_ensure.push(1e6 * t1.elapsed().as_secs_f64());
            }
            if tr {
                trace::emit(
                    "stepseg",
                    seg_e,
                    &format!("layer={il} seg=ensure cols={cols} i={}", i + 1),
                    1e3 * t1.elapsed().as_secs_f64(),
                );
            }
            let t2 = std::time::Instant::now();
            let seg = trace::mono();
            merge(self.gpu.run(&split.chunks[i + 1])?);
            if self.phases_on {
                self.ph_run.push(1e6 * t2.elapsed().as_secs_f64());
            }
            if tr {
                trace::emit(
                    "stepseg",
                    seg,
                    &format!("layer={il} seg=routed cols={cols} i={}", i + 1),
                    1e3 * t2.elapsed().as_secs_f64(),
                );
            }
        }
        Ok(merged)
    }

    /// Empties the sequence: GDN states, conv windows and the PLE history are zeroed (attention cells
    /// beyond the sequence length are never read).
    pub fn reset(&mut self) -> Result<()> {
        self.seated_pages.clear();
        self.clear_sweep();
        self.checkpoint_trim(0, true);
        self.commit = 0;
        self.step_first = None;
        self.awaiting = 0;
        self.h_src = HSrc::Zero;
        self.mtp_pos = 0;
        // XT29: the sequence is empty — drop cached experts in the scratch extension and force the
        // deep-KV plane maps to rebuild, so a direct vit-encode→step path (no prefill_cells in
        // between) cannot carry stale pointers into scratch the vision tower may have clobbered.
        self.invalidate_scratch_caches()?;
        let (states, scratch, win) = (&self.states, &self.scratch, self.ple_win);
        self.gpu.once(|r| {
            r.fill(&states.buffer, 0, states.buffer.size, 0);
            r.fill(&scratch.buffer, win - scratch.buffer.addr, WIN_BYTES, 0);
        })
    }
}

impl<'g> Decoder<'g> {
    /// Decodes token `tok` at position `pos` and samples the next one. `ple` = the gathered PLE embedding
    /// of this position (2048 floats). Returns the sampler output and the timings if `timed`.
    pub fn step(
        &mut self,
        tok: u32,
        pos: u32,
        ple: &[f32],
        p: &SampleParams,
    ) -> Result<(SampleOut, Option<gpu::Timings>)> {
        assert!(
            pos < self.ctx,
            "position {pos} beyond the context {}",
            self.ctx
        );
        assert_eq!(ple.len(), 2048);
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        self.flush()?;
        self.tier_before(tier::TRUNK, pos, 1)?;
        let tw = std::time::Instant::now();
        self.step_tick += 1;
        let tick_now = self.step_tick as u32;
        // XT72 v3: advance the moe_cache tick once per call and mirror it to step-buffer
        // word 9; the check kernel stamps dev_last_used with it (device-side recency).
        let mctick = self.moe_cache.as_mut().map_or(0, |mc| {
            if crate::moe_cache::device_check() {
                mc.tick += 1;
                mc.tick as u32
            } else {
                0
            }
        });
        {
            // SAFETY: the GPU is idle between steps (run waits for completion).
            let b = unsafe { self.step.bytes_mut() };
            b[0..4].copy_from_slice(&pos.to_le_bytes());
            b[4..8].copy_from_slice(&tok.to_le_bytes());
            b[STEP_TICK as usize..][..4].copy_from_slice(&tick_now.to_le_bytes());
            if mctick != 0 {
                b[STEP_MC_TICK as usize..][..4].copy_from_slice(&mctick.to_le_bytes());
            }
            let o = STEP_PLE as usize;
            for (i, v) in ple.iter().enumerate() {
                b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
            }
            let o = STEP_PARAMS as usize;
            b[o..o + p.as_bytes().len()].copy_from_slice(p.as_bytes());
        }
        self.host.write_s += tw.elapsed().as_secs_f64();
        let t = if let Some(sp) = self.cmd_split.take() {
            let res = self.run_split(&sp, 1);
            self.cmd_split = Some(sp);
            res?
        } else {
            self.gpu.run(self.cmd.as_ref().unwrap())?
        };
        self.h_src = HSrc::Plain { next: pos + 1 };
        let o = STEP_OUT as usize;
        let tr = std::time::Instant::now();
        let b = unsafe { self.step.bytes_mut() };
        let out = SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize]);
        self.host.readback_s += tr.elapsed().as_secs_f64();
        Ok((out, t))
    }

    /// [`Decoder::step`] for a token whose prediction is not needed (every prompt token but the last):
    /// the same step without the LM head (417 MB of weights) and the sampler. All state (KV, indexer,
    /// GDN, PLE history) and the final residual (the MTP block's hidden row) are written exactly as by
    /// `step`; the logits and the sampler output keep their old contents.
    pub fn step_quiet(&mut self, tok: u32, pos: u32, ple: &[f32]) -> Result<Option<gpu::Timings>> {
        assert!(
            pos < self.ctx,
            "position {pos} beyond the context {}",
            self.ctx
        );
        assert_eq!(ple.len(), 2048);
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        self.flush()?;
        self.tier_before(tier::TRUNK, pos, 1)?;
        if self.moe_cache.is_some() {
            if self.cmd_quiet_split.is_none() {
                let (sp, _, res_final) = self.record_split(true)?;
                assert_eq!(res_final, self.res_final);
                self.cmd_quiet_split = Some(sp);
            }
        } else if self.cmd_quiet.is_none() {
            let (c, _, res_final) = self.record(true)?;
            assert_eq!(res_final, self.res_final);
            self.cmd_quiet = Some(c);
        }
        self.step_tick += 1;
        let tick_now = self.step_tick as u32;
        // XT72 v3: advance the moe_cache tick once per call (word 9 mirror for dev_last_used).
        let mctick = self.moe_cache.as_mut().map_or(0, |mc| {
            if crate::moe_cache::device_check() {
                mc.tick += 1;
                mc.tick as u32
            } else {
                0
            }
        });
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.step.bytes_mut() };
        b[0..4].copy_from_slice(&pos.to_le_bytes());
        b[4..8].copy_from_slice(&tok.to_le_bytes());
        b[STEP_TICK as usize..][..4].copy_from_slice(&tick_now.to_le_bytes());
        if mctick != 0 {
            b[STEP_MC_TICK as usize..][..4].copy_from_slice(&mctick.to_le_bytes());
        }
        let o = STEP_PLE as usize;
        for (i, v) in ple.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let t = if let Some(sp) = self.cmd_quiet_split.take() {
            let res = self.run_split(&sp, 1);
            self.cmd_quiet_split = Some(sp);
            res?
        } else {
            self.gpu.run(self.cmd_quiet.as_ref().unwrap())?
        };
        self.h_src = HSrc::Plain { next: pos + 1 };
        Ok(t)
    }

    /// Execute the final prompt token exactly once, with the full target
    /// head and no sampler. No token, history entry or random draw is produced.
    #[cfg(feature = "probe4")]
    pub(crate) fn score_step(
        &mut self,
        tok: u32,
        pos: u32,
        ple: &[f32],
        labels: [u32; 2],
        full: bool,
    ) -> Result<[f32; 2]> {
        if pos >= self.ctx
            || tok >= N_VOCAB
            || labels[0] == labels[1]
            || labels.iter().any(|&v| v >= N_VOCAB)
            || !self.records("head")
            || self.awaiting != 0
            || ple.len() != 2048
        {
            return Err(gpu::Error::Missing("invalid score step".into()));
        }
        self.flush()?;
        self.tier_before(tier::TRUNK, pos, 1)?;
        let (cmd, _, _) = self.record_step(false, Some(labels))?;
        // SAFETY: all preceding work has completed. run waits for the
        // host barrier and fence before the output words are read.
        let b = unsafe { self.step.bytes_mut() };
        b[..4].copy_from_slice(&pos.to_le_bytes());
        b[4..8].copy_from_slice(&tok.to_le_bytes());
        for (dst, v) in b[STEP_PLE as usize..].chunks_exact_mut(4).zip(ple) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        self.gpu.run(&cmd)?;
        self.h_src = HSrc::Plain { next: pos + 1 };
        let pair = if full {
            let all = self.logits()?;
            labels.map(|id| all[id as usize])
        } else {
            std::array::from_fn(|i| {
                let j = STEP_OUT as usize + 4 * i;
                f32::from_le_bytes(b[j..j + 4].try_into().unwrap())
            })
        };
        if !pair.into_iter().all(f32::is_finite) || !(pair[0] - pair[1]).is_finite() {
            return Err(gpu::Error::Missing("non-finite scores".into()));
        }
        Ok(pair)
    }

    /// Reads the logits of the last step after in-place sampler penalties.
    pub fn logits(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; N_VOCAB as usize * 4];
        self.gpu.download(
            &self.scratch.buffer,
            self.s.logits - self.scratch.buffer.addr,
            &mut b,
        )?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
}

#[cfg(test)]
mod tests;
