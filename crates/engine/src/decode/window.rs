//! Windows of up to MAX_COLS columns (verification rounds, quiet prompt windows).

use super::*;

impl<'g> Decoder<'g> {
    /// Records the step for a verify window of `cols` columns (TODO 6.3): the same sequence as
    /// [`Decoder::record`] with every kernel in its multi-column form on the window scratch. Weights are
    /// read once per window where the kernel allows it (dense mat-vecs, mixers, router, shared expert).
    /// GDN states, conv windows and the PLE history are not advanced (lazy commit, TODO 6.4).
    /// `log`: also copy each layer's routed expert ids to the expert log (TODO B5).
    /// `split` = (a, b): the first `a` columns are the decoder's sequence, the other `b` the second
    /// one's ([`Decoder::split_on`], TODO MA1) — the sequence-bound kernels once per sequence.
    pub(super) fn record_window(
        &self,
        cols: u32,
        quiet: bool,
        log: bool,
        split: Option<(u32, u32)>,
    ) -> Result<(Commands<'g>, u64)> {
        let (k, s) = (&self.k, &self.ws);
        let step = self.step.addr;
        // (step header, first column, columns) per sequence; the second with its own buffers
        let second = split.map(|(a, b)| {
            assert_eq!(a + b, cols);
            (self.second().expect("a second sequence"), a, b)
        });
        let second = second.as_ref().map(|(sp, a, b)| (sp, *a, *b));
        let own_cols = second.map_or(cols, |(_, a, _)| a);
        let mut r: Recorder<'g> = if self.span && !self.timed {
            self.gpu.record_span()?
        } else {
            self.gpu.record(self.timed)?
        };
        // Debug (bisecting differences against the plain step): WIN_PLAIN = comma-separated families
        // (gdn, ple) recorded with the plain single-token kernels. Only meaningful for 1-column windows
        // that are all accepted: those kernels advance the state at once and ignore the commit count.
        let plain = std::env::var("WIN_PLAIN").unwrap_or_default();
        let plain = |f: &str| cols == 1 && plain.split(',').any(|x| x == f);
        // timing ablation ([`Decoder::set_skip`])
        let on = |f: &str| self.records(f);
        let (mut cur, mut m) = (0usize, 0usize);
        let mut pending: Option<Combine> = None;
        // column c's token id = word 4 + c (the embed kernel reads word 1 + c of its step address)
        k.ple
            .record_embed_cols(&mut r, &self.ple, step + STEP_WIN_TOK - 4, s.res[cur], cols);
        r.barrier();
        for (il, l) in self.layers.iter().enumerate() {
            if il == 1 {
                let c = pending.take().unwrap();
                for col in 0..cols as u64 {
                    k.hc.record_combine(
                        &mut r,
                        s.res[cur] + col * 8192 * 4,
                        c.out + col * 2048 * 4,
                        c.inj + col * 16,
                    );
                }
                r.barrier();
                if !on("ple") {
                } else if plain("ple") {
                    k.ple.record_ple(
                        &mut r,
                        &k.mv,
                        &self.ple,
                        &s.ple,
                        self.eps,
                        step + STEP_WIN_PLE,
                        self.ple_win,
                        s.res[cur],
                    );
                } else {
                    let mut seqs = vec![crate::ple::PleSeq {
                        step,
                        win: self.ple_win,
                        store: self.ple_store,
                        c0: 0,
                        cols: own_cols,
                    }];
                    if let Some((sp, a, b)) = second {
                        seqs.push(crate::ple::PleSeq {
                            step: step + STEP_SEQ_B,
                            win: sp.ple_win,
                            store: sp.ple_store,
                            c0: a,
                            cols: b,
                        });
                    }
                    k.ple.record_ple_window_seqs(
                        &mut r,
                        &k.mv,
                        &self.ple,
                        &s.ple,
                        self.eps,
                        &seqs,
                        step + STEP_WIN_PLE,
                        s.res[cur],
                        cols,
                    );
                }
                r.barrier();
            }
            for side in 0..2 {
                let mw = if side == 0 { &l.hc_attn } else { &l.hc_ffn };
                if on("mixers") {
                    self.record_mixer(
                        &mut r,
                        true,
                        mw,
                        s.res[cur],
                        pending,
                        s.res[1 - cur],
                        s.mixed,
                        s.inj[m % 2],
                        cols,
                    );
                }
                r.barrier();
                cur = 1 - cur;
                if side == 0 {
                    match &l.mixer {
                        Mixer::Gdn(..) if !on("gdn") => {}
                        Mixer::Attn(..) if !on("attn") => {}
                        Mixer::Gdn(w, st) if plain("gdn") => k
                            .gdn
                            .record(&mut r, &k.mv, w, &s.gdn, self.eps, *st, s.mixed, s.out),
                        Mixer::Gdn(w, st) => {
                            let mut seqs = vec![crate::gdn::GdnSeq {
                                state: *st,
                                store: self.gdn_stores[il].as_ref().unwrap(),
                                step,
                                c0: 0,
                                cols: own_cols,
                            }];
                            if let Some((sp, a, b)) = second {
                                seqs.push(crate::gdn::GdnSeq {
                                    state: *st - self.states.buffer.addr + sp.states,
                                    store: sp.gdn_stores[il].as_ref().unwrap(),
                                    step: step + STEP_SEQ_B,
                                    c0: a,
                                    cols: b,
                                });
                            }
                            k.gdn.record_window_seqs(
                                &mut r, &k.mv, w, &s.gdn, self.eps, &seqs, s.mixed, s.out, cols,
                            )
                        }
                        Mixer::Attn(w, c) => {
                            let mut seqs = vec![crate::attn::AttnSeq {
                                cache: c,
                                step,
                                c0: 0,
                                cols: own_cols,
                                mpos: k.attn.mpos,
                            }];
                            if let Some((sp, a, b)) = second {
                                seqs.push(crate::attn::AttnSeq {
                                    cache: sp.attn[il].as_ref().unwrap(),
                                    step: step + STEP_SEQ_B,
                                    c0: a,
                                    cols: b,
                                    mpos: sp.mpos,
                                });
                            }
                            k.attn.record_cols_seqs(
                                &mut r,
                                &k.mv,
                                w,
                                &s.attn,
                                &seqs,
                                self.eps,
                                self.rope_base,
                                s.mixed,
                                s.out,
                                cols,
                            )
                        }
                    }
                } else {
                    let (routed, shared) = (on("moe") && on("routed"), on("moe") && on("shared"));
                    k.moe.record_parts(
                        &mut r, &k.mv, &l.moe, &s.moe, s.mixed, s.out, cols, routed, shared,
                    );
                }
                r.barrier();
                // the router's ids of this layer, before the next layer's router rewrites them (a
                // barrier lies between: the next mixer's)
                if let (true, 1, Some((dst, off))) = (log, side, self.elog_dst(il)) {
                    let src = &self.wscratch.buffer;
                    r.copy(src, s.moe.ids - src.addr, dst, off, cols as u64 * 32);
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
            true,
            &self.head.mixer,
            s.res[cur],
            pending,
            s.res[1 - cur],
            s.mixed,
            0,
            cols,
        );
        cur = 1 - cur;
        if quiet {
            r.barrier_host();
            return Ok((r.finish()?, s.res[cur]));
        }
        r.barrier();
        if on("head") {
            k.mv.record_batch(
                &mut r,
                self.head.ty,
                self.head.w,
                2048,
                N_VOCAB,
                s.mixed,
                s.logits,
                &Batch::cols(cols, 2048, N_VOCAB),
            );
        }
        r.barrier();
        if on("sampler") {
            k.smp.record_cols(
                &mut r,
                s.logits,
                N_VOCAB,
                s.cand,
                step + STEP_WIN_PARAMS,
                STEP_WIN_PARAMS_STRIDE,
                step + STEP_WIN_OUT,
                STEP_WIN_OUT_STRIDE,
                cols,
            );
        }
        r.barrier_host();
        Ok((r.finish()?, s.res[cur]))
    }

    pub(super) fn record_window_split(
        &self,
        cols: u32,
        quiet: bool,
    ) -> Result<(SplitCmds<'g>, u64)> {
        let mc = self.moe_cache.as_ref().unwrap();
        let (k, s) = (&self.k, &self.ws);
        let step = self.step.addr;
        let base = self.wscratch.buffer.addr;
        let mut chunks = Vec::with_capacity(mc.spilled.len() + 1);
        let mut split_layers = Vec::with_capacity(mc.spilled.len());
        let mut r: Recorder<'g> = if self.span && !self.timed {
            self.gpu.record_span()?
        } else {
            self.gpu.record(self.timed)?
        };
        let plain = std::env::var("WIN_PLAIN").unwrap_or_default();
        let plain = |f: &str| cols == 1 && plain.split(',').any(|x| x == f);
        let on = |f: &str| self.records(f);
        let (mut cur, mut m) = (0usize, 0usize);
        let mut pending: Option<Combine> = None;
        k.ple
            .record_embed_cols(&mut r, &self.ple, step + STEP_WIN_TOK - 4, s.res[cur], cols);
        r.barrier();
        for (il, l) in self.layers.iter().enumerate() {
            if il == 1 {
                let c = pending.take().unwrap();
                for col in 0..cols as u64 {
                    k.hc.record_combine(
                        &mut r,
                        s.res[cur] + col * 8192 * 4,
                        c.out + col * 2048 * 4,
                        c.inj + col * 16,
                    );
                }
                r.barrier();
                if !on("ple") {
                } else if plain("ple") {
                    k.ple.record_ple(
                        &mut r,
                        &k.mv,
                        &self.ple,
                        &s.ple,
                        self.eps,
                        step + STEP_WIN_PLE,
                        self.ple_win,
                        s.res[cur],
                    );
                } else {
                    k.ple.record_ple_window(
                        &mut r,
                        &k.mv,
                        &self.ple,
                        &s.ple,
                        self.eps,
                        step,
                        step + STEP_WIN_PLE,
                        self.ple_win,
                        self.ple_store,
                        s.res[cur],
                        cols,
                    );
                }
                r.barrier();
            }
            for side in 0..2 {
                let mw = if side == 0 { &l.hc_attn } else { &l.hc_ffn };
                if on("mixers") {
                    self.record_mixer(
                        &mut r,
                        true,
                        mw,
                        s.res[cur],
                        pending,
                        s.res[1 - cur],
                        s.mixed,
                        s.inj[m % 2],
                        cols,
                    );
                }
                r.barrier();
                cur = 1 - cur;
                if side == 0 {
                    match &l.mixer {
                        Mixer::Gdn(..) if !on("gdn") => {}
                        Mixer::Attn(..) if !on("attn") => {}
                        Mixer::Gdn(w, st) if plain("gdn") => k
                            .gdn
                            .record(&mut r, &k.mv, w, &s.gdn, self.eps, *st, s.mixed, s.out),
                        Mixer::Gdn(w, st) => k.gdn.record_window(
                            &mut r,
                            &k.mv,
                            w,
                            &s.gdn,
                            self.eps,
                            *st,
                            self.gdn_stores[il].as_ref().unwrap(),
                            step,
                            s.mixed,
                            s.out,
                            cols,
                        ),
                        Mixer::Attn(w, c) => k.attn.record_cols(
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
                            cols,
                        ),
                    }
                    r.barrier();
                } else {
                    let (routed, shared) = (on("moe") && on("routed"), on("moe") && on("shared"));
                    if mc.spilled.contains(&il) {
                        k.moe.record_route_and_shared(
                            &mut r, &k.mv, &l.moe, &s.moe, s.mixed, cols, routed, shared,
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
                                cols * 8,
                                crate::moe_cache::freq_halflife(),
                            );
                            r.barrier();
                            r.copy(
                                mc.dev_miss.as_ref().unwrap(),
                                0,
                                mc.stage_miss.as_ref().unwrap(),
                                0,
                                264,
                            );
                        } else {
                            r.copy(
                                &self.wscratch.buffer,
                                s.moe.ids - base,
                                &mc.ids_bar,
                                0,
                                cols as u64 * 32,
                            );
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
                            &mut r, &k.mv, &l.moe, &s.moe, s.mixed, s.out, cols, routed,
                        );
                    } else {
                        k.moe.record_parts(
                            &mut r, &k.mv, &l.moe, &s.moe, s.mixed, s.out, cols, routed, shared,
                        );
                    }
                    r.barrier();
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
            true,
            &self.head.mixer,
            s.res[cur],
            pending,
            s.res[1 - cur],
            s.mixed,
            0,
            cols,
        );
        cur = 1 - cur;
        if quiet {
            r.barrier_host();
            chunks.push(r.finish()?);
            return Ok((
                SplitCmds {
                    chunks,
                    layers: split_layers,
                },
                s.res[cur],
            ));
        }
        r.barrier();
        if on("head") {
            k.mv.record_batch(
                &mut r,
                self.head.ty,
                self.head.w,
                2048,
                N_VOCAB,
                s.mixed,
                s.logits,
                &Batch::cols(cols, 2048, N_VOCAB),
            );
        }
        r.barrier();
        if on("sampler") {
            k.smp.record_cols(
                &mut r,
                s.logits,
                N_VOCAB,
                s.cand,
                step + STEP_WIN_PARAMS,
                STEP_WIN_PARAMS_STRIDE,
                step + STEP_WIN_OUT,
                STEP_WIN_OUT_STRIDE,
                cols,
            );
        }
        r.barrier_host();
        chunks.push(r.finish()?);
        Ok((
            SplitCmds {
                chunks,
                layers: split_layers,
            },
            s.res[cur],
        ))
    }

    /// Verify up to [`Decoder::verify_cols`] tokens at positions `pos ..` in one step, as if
    /// they were decoded one by one, and samples after each of them (`params[c]` for column c). `ples` =
    /// the gathered PLE embeddings of the columns (2048 floats each). The attention caches are appended,
    /// but GDN states, conv windows and the PLE history stay at the committed sequence: call
    /// [`Decoder::accept`] with the number of columns that become part of the sequence before the next
    /// window, which then commits exactly those. Each column's result is bit-identical to plain steps.
    pub fn window(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
        params: &[SampleParams],
    ) -> Result<(Vec<Pick>, Option<gpu::Timings>)> {
        assert_eq!(params.len(), toks.len());
        if toks.len() > MAX_COLS {
            return self.wide_run(toks, pos, ples, params);
        }
        let t = self.window_run(toks, pos, ples, Some(params))?;
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.step.bytes_mut() };
        let tr = std::time::Instant::now();
        let outs = (0..toks.len())
            .map(|c| {
                Pick::from_bytes(&b[(STEP_WIN_OUT + c as u64 * STEP_WIN_OUT_STRIDE) as usize..])
            })
            .collect();
        self.host.readback_s += tr.elapsed().as_secs_f64();
        Ok((outs, t))
    }

    /// The whole sampler output of column `col` of the last window (candidates and probabilities;
    /// [`Decoder::window`] reads only the head).
    pub fn window_out(&mut self, col: u32) -> SampleOut {
        assert!(col < self.win_last.0);
        if self.win_last.0 as usize > MAX_COLS {
            return self.wide_out(col as usize);
        }
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.step.bytes_mut() };
        let o = (STEP_WIN_OUT + col as u64 * STEP_WIN_OUT_STRIDE) as usize;
        SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize])
    }

    /// [`Decoder::window`] for tokens whose predictions are not needed (a prompt, 4 tokens at a time:
    /// every weight is read once per window instead of once per token): the same step without the LM
    /// head and the sampler. State, caches and the window residual are written exactly as by `window`;
    /// [`Decoder::accept`] the columns afterwards.
    pub fn window_quiet(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
    ) -> Result<Option<gpu::Timings>> {
        self.window_run(toks, pos, ples, None)
    }

    pub(super) fn window_run(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
        params: Option<&[SampleParams]>,
    ) -> Result<Option<gpu::Timings>> {
        let cols = toks.len();
        assert!((1..=MAX_COLS).contains(&cols), "1..=4 columns");
        assert!(
            pos as usize + cols <= self.ctx as usize,
            "window beyond the context"
        );
        assert_eq!(ples.len(), cols * 2048);
        assert_eq!(self.awaiting, 0, "accept() the previous window first");
        if self.commit as usize > MAX_COLS {
            self.flush_wide()?;
        }
        let t_ph = std::time::Instant::now();
        self.tier_before(tier::TRUNK, pos, cols as u32)?;
        if self.phases_on {
            self.ph_tier.push(1e6 * t_ph.elapsed().as_secs_f64());
        }
        let quiet = params.is_none();
        let log = !quiet && self.elog_tick();
        let use_split = self.moe_cache.is_some() && !log;
        if use_split {
            if quiet && self.cmd_winq_split[cols - 1].is_none() {
                self.cmd_winq_split[cols - 1] = Some(self.record_window_split(cols as u32, true)?);
            } else if !quiet && self.cmd_win_split[cols - 1].is_none() {
                self.cmd_win_split[cols - 1] = Some(self.record_window_split(cols as u32, false)?);
            }
        } else {
            if quiet && self.cmd_winq[cols - 1].is_none() {
                self.cmd_winq[cols - 1] =
                    Some(self.record_window(cols as u32, true, false, None)?);
            }
            if log {
                self.elog_cmd(cols)?;
            } else if !quiet && self.cmd_win[cols - 1].is_none() {
                self.cmd_win[cols - 1] =
                    Some(self.record_window(cols as u32, false, false, None)?);
            }
        }
        let tw = std::time::Instant::now();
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
        b[STEP_TICK as usize..][..4].copy_from_slice(&tick_now.to_le_bytes());
        if mctick != 0 {
            b[STEP_MC_TICK as usize..][..4].copy_from_slice(&mctick.to_le_bytes());
        }
        let o = STEP_COMMIT_WORD as usize * 4;
        b[o..o + 4].copy_from_slice(&self.commit.to_le_bytes());
        for (c, t) in toks.iter().enumerate() {
            let o = STEP_WIN_TOK as usize + 4 * c;
            b[o..o + 4].copy_from_slice(&t.to_le_bytes());
        }
        let o = STEP_WIN_PLE as usize;
        for (i, v) in ples.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (c, p) in params.unwrap_or(&[]).iter().enumerate() {
            let o = (STEP_WIN_PARAMS + c as u64 * STEP_WIN_PARAMS_STRIDE) as usize;
            b[o..o + p.as_bytes().len()].copy_from_slice(p.as_bytes());
        }
        self.host.write_s += tw.elapsed().as_secs_f64();
        let (t, res) = if use_split {
            let (sp, res) = if quiet {
                self.cmd_winq_split[cols - 1].take().unwrap()
            } else {
                self.cmd_win_split[cols - 1].take().unwrap()
            };
            let t = self.run_split(&sp, cols);
            if quiet {
                self.cmd_winq_split[cols - 1] = Some((sp, res));
            } else {
                self.cmd_win_split[cols - 1] = Some((sp, res));
            }
            (t?, res)
        } else {
            let (cmd, res) = if quiet {
                self.cmd_winq[cols - 1].as_ref().unwrap()
            } else if log {
                self.elog.as_ref().unwrap().cmd_for(cols)
            } else {
                self.cmd_win[cols - 1].as_ref().unwrap()
            };
            let res = *res;
            let t = self.gpu.run(cmd)?;
            (t, res)
        };
        if log {
            self.elog_read(cols);
        }
        self.win_last = (cols as u32, res);
        self.win_pos = pos;
        self.h_src = HSrc::Lost;
        self.commit = 0;
        self.awaiting = cols as u32;
        Ok(t)
    }
}
