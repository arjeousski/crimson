//! Attention layer of a chunk.

use super::*;
mod selection;

/// Push constants of `pf_attn_q8.comp`: `SparseArgs` plus the DC3 stage map/planes/slots (XT76).
/// Separate from `SparseArgs` so the decode `attn_sparse` layout is untouched.
#[repr(C)]
#[derive(Clone, Copy)]
struct PfQ8Args {
    step: u64,
    sel: u64,
    nsel: u64,
    q: u64,
    kc: u64,
    vc: u64,
    part: u64,
    scale: f32,
    chunk: u32,
    sel_stride: u32,
    ring_end: u32,
    kh: u64,
    vh: u64,
    smap: u64,
    sk: u64,
    sv: u64,
    slots: u32,
}
unsafe impl Args for PfQ8Args {}

impl<'g> Decoder<'g> {
    /// Attention layer of a chunk: `mixed` → `out`; K/V cells, raw keys and pooled keys of the chunk's
    /// positions are appended first, then every token attends up to its own position. `ia` = the
    /// layer's index among the attention layers (0..10, for the selection dump).
    /// Returns true if the stage counter was captured.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pf_attn(
        &self,
        r: &mut Recorder<'g>,
        pf: &Prefill,
        w: &AttnW,
        cache: &AttnCache,
        n: u32,
        nr: u32,
        pos0: u32,
        ia: usize,
    ) -> bool {
        r.section("dc3_layer");
        let a = &pf.a;
        let all = cache.tiered();
        let (s, bytes) = attn_s(a.fam, pf_max() as u64, self.ctx, all);
        assert!(bytes <= a.fam_bytes);
        let g = &pf.gemm;
        // decoded weights, back to back
        let mut wb = Bump(a.wbig);
        let mats = [
            (&w.q, 8192u32, s.qf, "gemm_f16:attn_q"),
            (&w.k, 512, s.kf, "gemm_f16:attn_k"),
            (&w.v, 512, s.vf, "gemm_f16:attn_v"),
            (&w.ik, 128, s.ikf, "gemm_f16:attn_ik"),
            (&w.iq, 512, s.iqf, "gemm_f16:attn_iq"),
        ];
        let wa: Vec<u64> = mats
            .iter()
            .map(|m| wb.take(pf.gemm.w_scratch(m.1, 2048)))
            .collect();
        assert!(wb.0 - a.wbig <= W_BYTES * if g.split { 2 } else { 1 });
        let prods: Vec<Prod> = mats
            .iter()
            .zip(&wa)
            .map(|(m, &d)| Prod {
                role: m.3,
                ty: m.0.ty,
                w: m.0.addr,
                k: 2048,
                rows: m.1,
                wt: d,
                x16: a.mixed16,
                x16_lo: a.mixed16_lo,
                x32: a.mixed,
                xs: 2048,
                c: m.2,
                cs: m.1,
            })
            .collect();
        let out = Prod {
            role: "gemm_f16:attn_out",
            ty: w.out.ty,
            w: w.out.addr,
            k: ATTN_OUT.1,
            rows: ATTN_OUT.0,
            wt: a.wbig,
            x16: s.o16,
            x16_lo: s.o16_lo,
            x32: s.o,
            xs: 4096,
            c: a.out,
            cs: 2048,
        };
        r.phase("attn_decode");
        for p in &prods {
            self.pf_dec(r, pf, p);
        }
        r.barrier();
        r.phase("attn_projection");
        for p in &prods {
            self.pf_mul(r, pf, p, n);
        }
        r.barrier();
        // Input projections have consumed their weights. Decode the output projection
        // into the same scratch while the attention input preparation runs.
        r.phase("attn_decode");
        self.pf_dec(r, pf, &out);
        r.phase("attn_prep");
        let step = a.rounds;
        let rope_scale = self.rope_base.powf(-2.0 / 64.0);
        let local = pf.pair.as_ref().and_then(|p| p.local.as_ref());
        let index = self.sweep_index(ia);
        let pooled = index.map_or(cache.pooled(), |(b, o)| b.addr + o);
        let args = PrepArgs {
            step,
            qf: s.qf,
            kf: s.kf,
            vf: s.vf,
            ikf: s.ikf,
            iqf: s.iqf,
            qn: w.q_norm,
            kn: w.k_norm,
            iqn: w.iq_norm,
            ikn: w.ik_norm,
            q: s.q,
            iq: s.iq,
            kc: local.map_or(cache.k(), |s| s.k),
            vc: local.map_or(cache.v(), |s| s.v),
            ring: pooled + u64::from(cache.ctx) * 64,
            pooled,
            eps: self.eps,
            rope_scale,
            mpos: self.k.attn.mpos,
        };
        if let Some(l) = local {
            self.sweep_copy(r, ia, pos0, true);
            r.phase("attn_prep");
            args!(MappedPrep {
                base: PrepArgs,
                pin: u32,
                layer: u32
            });
            r.dispatch(
                &l.prep,
                [if pf.xtx.is_some() { 24 } else { 23 }, nr, 1],
                &MappedPrep {
                    base: args,
                    pin: l.pin,
                    layer: ia as u32,
                },
            );
        } else {
            r.dispatch(
                self.k.attn.prep_k(cache.q8),
                [if pf.xtx.is_some() { 24 } else { 23 }, nr, 1],
                &args,
            );
        }
        r.barrier();
        if let Some(split) = pf.score_mm {
            // the rounds read the indexer queries as f16 tiles (nothing else reads them)
            self.k.attn.record_iq16(r, s.iq, nr, split);
            r.barrier();
        }
        // only the real tokens wrote cells and attend (the padding's rows keep whatever they held)
        assert_eq!(CHUNK, 64);
        let deep = !self.k.attn.shallow();
        let rounds = nr.div_ceil(ATT_ROUND);
        let ring_end = pf.ring_end.unwrap_or_else(|| tier::ring_end(pos0, n));
        // TODO DC3: on a tiered cache `sel` has every column's selection; a deep chunk scores and selects
        // all rounds first, stages the layer's cold blocks once, then attends round by round
        let stage = (pf.a.stage.as_ref()).filter(|_| {
            local.is_none() && pf.stage_on && all && deep && cache.q8
        });
        let sel_of = |b: u32| {
            s.sel
                + if all {
                    (b * ATT_ROUND) as u64 * SEL_COL_BYTES
                } else {
                    0
                }
        };
        let attend = |r: &mut Recorder<'g>, b, stage| {
            self.pf_attend(
                r,
                pf,
                &s,
                cache,
                ia,
                b,
                nr,
                pos0,
                ring_end,
                deep,
                sel_of(b),
                stage,
            );
        };
        let stats = pf
            .pair
            .as_ref()
            .and_then(|p| p.stats.as_ref())
            .filter(|_| deep && cache.q8);
        if let Some(stats) = stats {
            r.phase("diagnostic");
            stats.begin(r, pf);
        }
        for b in 0..rounds {
            self.pf_select(r, pf, &s, cache, b, nr, pos0, ia, sel_of(b));
            if stage.is_none() {
                attend(r, b, None);
            }
        }
        #[cfg(all(test, feature = "kv-replay"))]
        if ia == 9 && batch::sweep::variants::selected(pos0) {
            assert!(all && nr == 2048);
            batch::sweep::variants::capture(r, pf, &s);
        }
        if let Some(st) = stage {
            let pb = &pf.buf;
            // the kernels get these as addresses: nothing on the card checks them
            pb.check_addr("stage map", st.map, st.map_bytes);
            pb.check_addr("stage count", st.count, 16);
            pb.check_addr("stage planes", st.sk, 2 * (st.sv - st.sk));
            pb.check_addr("selections", s.sel, nr as u64 * SEL_COL_BYTES);
            r.phase("stage_clear");
            r.fill(pb, st.map - pb.addr, st.map_bytes, u32::MAX);
            r.fill(pb, st.count - pb.addr, 16, 0);
            r.barrier();
            let stage_k = pf
                .pair
                .as_ref()
                .and_then(|p| p.stage_kernel())
                .or(pf.stage_k.as_ref())
                .expect("a tiered cache");
            r.section("dc3_start");
            r.phase("stage");
            pair::record_stage_k(r, stage_k, cache, ring_end, s.sel, nr, st);
            r.section("dc3_stage");
            r.barrier();
            if pf.stage_samples.is_some() {
                // Snapshot before scratch reuse. PLE finished at layer 1, before
                // the first attention at layer 3. Its mapped input is now idle.
                r.phase("diagnostic");
                r.copy(pb, st.count - pb.addr, &pf.ple_emb, 4 * ia as u64, 4);
            }
            for b in 0..rounds {
                attend(r, b, Some(st));
            }
        }
        if let Some(stats) = stats {
            r.phase("diagnostic");
            stats.finish(r, pf, stage, s.sel, ia, pos0, nr, ring_end);
        }
        // The last pf_attend barrier ends all reads of the stage before out writes
        // to the mixer range again. The gated combine also consumed qf by now.
        r.phase("attn_prep");
        g.record_pack(r, s.o, 4096, 4096, n, s.o16, s.o16_lo);
        r.barrier();
        r.phase("attn_projection");
        self.pf_mul(r, pf, &out, n);
        if local.is_some() {
            self.sweep_copy(r, ia, pos0 + nr, false);
        }
        stats.is_some() || (stage.is_some() && pf.stage_samples.is_some())
    }

    /// Sparse attention and the gated combine of round `b` over the selection `sel`.
    #[allow(clippy::too_many_arguments)]
    fn pf_attend(
        &self,
        r: &mut Recorder<'g>,
        pf: &Prefill,
        s: &AttnS,
        cache: &AttnCache,
        ia: usize,
        b: u32,
        nr: u32,
        pos0: u32,
        ring_end: u32,
        deep: bool,
        sel: u64,
        stage: Option<&Stage>,
    ) {
        let cols = ATT_ROUND.min(nr - b * ATT_ROUND);
        let c0 = (b * ATT_ROUND) as u64;
        let rstep = pf.a.rounds + 16 * b as u64;
        let mut chunks = N_CHUNKS;
        if let Some(pair) = pf.pair.as_ref().filter(|_| cache.q8) {
            chunks = pair::PARTIALS;
            let q = s.q + c0 * 4096 * 4;
            let end = pos0 + b * ATT_ROUND + cols;
            pair.record(
                r, cache, ia, deep, rstep, end, ring_end, sel, q, s.uni, s.part, cols, stage,
            );
        } else if cache.q8 && !pf.attn_f32 {
            // WMMA prefill (`pf_attn_q8`): staged cold blocks read from the stage planes (XT76).
            r.phase("independent");
            let sparse = match &pf.attn_q8_ring {
                Some(ring) if !self.k.attn.shallow() => ring,
                _ => &pf.attn_q8,
            };
            let (smap, sk, sv, slots) =
                stage.map_or((0, 0, 0, 0), |st| (st.map, st.sk, st.sv, st.slots));
            r.dispatch(
                sparse,
                [N_CHUNKS, 2 * cols, 1],
                &PfQ8Args {
                    step: rstep,
                    sel,
                    nsel: sel + TOP_BLOCKS as u64 * 4,
                    q: s.q + c0 * 4096 * 4,
                    kc: cache.k(),
                    vc: cache.v(),
                    part: s.part,
                    scale: 1.0 / 16.0,
                    chunk: CHUNK,
                    sel_stride: TOP_BLOCKS + 4,
                    ring_end,
                    kh: cache.hk(),
                    vh: cache.hv(),
                    smap,
                    sk,
                    sv,
                    slots,
                },
            );
        } else {
            r.phase("independent");
            let sparse = self.k.attn.sparse_k(cache.q8);
            let slot = if cache.slots != 0 && !self.k.attn.shallow() {
                cache.slot_args()
            } else {
                (0, 0, 0)
            };
            r.dispatch(
                sparse,
                [N_CHUNKS, 2 * cols, 1],
                &SparseArgs {
                    step: rstep,
                    sel,
                    nsel: sel + TOP_BLOCKS as u64 * 4,
                    q: s.q + c0 * 4096 * 4,
                    kc: cache.k(),
                    vc: cache.v(),
                    part: s.part,
                    scale: 1.0 / 16.0,
                    chunk: CHUNK,
                    sel_stride: TOP_BLOCKS + 4,
                    ring_end,
                    kh: cache.hk(),
                    vh: cache.hv(),
                    // the ring form of `attn_sparse` reads slots; `pf_attn_q8` has no such fields
                    smap: slot.0,
                    sk: slot.1,
                    sv: slot.2,
                },
            );
        }
        r.barrier();
        r.phase("attn_combine");
        self.k.attn.record_combine_n(
            r,
            s.part,
            s.qf + c0 * 8192 * 4,
            s.o + c0 * 4096 * 4,
            cols,
            chunks,
        );
        r.barrier();
    }
}

/// Bytes of one column in the round's selection scratch: [`TOP_BLOCKS`] block ids, the count, padding.
pub(super) const SEL_COL_BYTES: u64 = (TOP_BLOCKS as u64 + 4) * 4;

/// Offset of attention layer `ia`'s round `b` in the selection dump (`[layer][round][column]`).
pub(super) fn sel_dump_at(ia: usize, b: usize) -> u64 {
    ((ia * (pf_max() / ATT_ROUND) as usize + b) as u64) * ATT_ROUND as u64 * SEL_COL_BYTES
}
