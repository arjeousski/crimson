//! Gated delta-net layer of a chunk.

use super::*;

args!(NormPackArgs {
    o: u64,
    z: u64,
    gamma: u64,
    y16: u64,
    eps: f32,
    nr: u32
});

// D3 uses the tail of the shared family region after the live GDN buffers.
// Each 16-token block holds 16 pairs of K,Q and 32 sets of T,P and gates.
#[cfg(feature = "kernel-tuning")]
pub(super) const PREP_BYTES: u64 = 16 * 8192 + 32 * 1216;

#[cfg(feature = "kernel-tuning")]
pub(super) fn prep_kernels(gpu: &Gpu) -> Result<[Kernel; 2]> {
    Ok([
        gpu.kernel("xp_gdn_prep", kernels::XP_GDN_PREP, 32, &[0])?,
        gpu.kernel("xp_gdn_scan", kernels::XP_GDN_PREP, 32, &[1])?,
    ])
}

impl<'g> Decoder<'g> {
    /// GDN layer of a chunk: `mixed` → `out`; the state and the conv window advance by the `nr` real
    /// tokens (the first of the chunk's `n`).
    pub(super) fn pf_gdn(
        &self,
        r: &mut Recorder<'g>,
        pf: &Prefill,
        w: &GdnW,
        state: u64,
        n: u32,
        nr: u32,
    ) {
        let a = &pf.a;
        let (s, bytes) = gdn_s(a.fam, pf_max() as u64, a.wbig, pf.exp_split);
        assert!(bytes <= a.fam_bytes);
        let g = &pf.gemm;
        let w_ba = a.wbig + pf.gemm.w_scratch(12288, 2048);
        let mixed = |role, ty, w, rows, wt, c, cs| Prod {
            role,
            ty,
            w,
            k: 2048,
            rows,
            wt,
            x16: a.mixed16,
            x16_lo: a.mixed16_lo,
            x32: a.mixed,
            xs: 2048,
            c,
            cs,
        };
        let qkvz = mixed(
            "gemm_f16:qkvz",
            w.qkvz_ty,
            w.qkvz,
            12288,
            a.wbig,
            s.qkvz,
            12288,
        );
        let ba = mixed("gemm_f16:ba", w.ba_ty, w.ba, 64, w_ba, s.ba, 64);
        let out = Prod {
            role: "gemm_f16:ssm_out",
            ty: w.out_ty,
            w: w.out,
            k: 4096,
            rows: 2048,
            wt: a.wbig,
            x16: s.y16,
            x16_lo: s.y16_lo,
            x32: s.y,
            xs: 4096,
            c: a.out,
            cs: 2048,
        };
        r.phase("gdn_decode");
        self.pf_dec2(r, pf, &qkvz, n);
        self.pf_dec(r, pf, &ba);
        r.barrier();
        r.phase("gdn_projection");
        self.pf_mul2(r, pf, &qkvz, n);
        self.pf_mul(r, pf, &ba, n);
        r.barrier();
        r.phase("gdn_conv");
        let win = GdnState::win(state);
        let conv = ConvArgs {
            qkv: s.qkvz,
            w: w.conv,
            win,
            outv: s.qkv,
            eps: self.eps,
            stride: 12288,
        };
        if let Some(xtx) = &pf.xtx {
            let (k, tile) = (&xtx.conv, 4);
            // The projections have completed. Read their native layout and
            // reuse BA only after all of its writers are finished. The
            // following barrier publishes both QKV and the new gates.
            args!(ConvTile {
                conv: ConvArgs,
                ba: u64,
                dt_bias: u64,
                a: u64
            });
            assert!(n.is_multiple_of(tile));
            r.dispatch(
                k,
                [64, n / tile, 1],
                &ConvTile {
                    conv,
                    ba: s.ba,
                    dt_bias: w.dt_bias,
                    a: w.a,
                },
            );
        } else {
            r.dispatch(&pf.conv, [64, n, 1], &conv);
        }
        // Both convolution paths need the output projection weights before pf_mul.
        r.phase("gdn_decode");
        self.pf_dec(r, pf, &out);
        r.barrier();
        // the conv window becomes the raw projections of the last three tokens of [window | chunk]
        // (oldest first; a row that stays in the window moves down before its place is written)
        r.phase("gdn_conv");
        let st = &self.states.buffer;
        for i in 0..3u64 {
            let dst = win + i * 8192 * 4 - st.addr;
            match (i + nr as u64).checked_sub(3) {
                Some(t) => r.copy(
                    &pf.buf,
                    s.qkvz + t * 12288 * 4 - pf.buf.addr,
                    st,
                    dst,
                    8192 * 4,
                ),
                None => {
                    // the next copy writes the row this one reads: without a barrier the two can
                    // run out of order (chunks of 1 or 2 tokens diverged in 5 of 14 runs, 2026-12-06)
                    r.copy(st, dst + nr as u64 * 8192 * 4, st, dst, 8192 * 4);
                    r.barrier();
                }
            }
        }
        r.phase("gdn_scan");
        let use_wmma = std::env::var("PF_GDN_WMMA").is_ok_and(|v| v == "1")
            && !std::env::var("PF_EXACT").is_ok_and(|v| v == "1");
        let sequential = |r: &mut Recorder<'g>| {
            r.dispatch(
                &pf.delta.0,
                [pf.delta.1, 32, 1],
                &DeltaArgs {
                    s: state,
                    qkv: s.qkv,
                    ba: s.ba,
                    dt_bias: w.dt_bias,
                    a: w.a,
                    o: s.o,
                    n: nr,
                    ba_stride: 64,
                    n_all: n,
                    pad: 0,
                },
            );
        };
        if nr >= 16 && use_wmma {
            let n_chunks = nr.div_ceil(16);
            r.dispatch(
                &pf.gdn_prep,
                [16, n_chunks, 1],
                &GdnPrepArgs {
                    qkv: s.qkv,
                    ba: s.ba,
                    dt_bias: w.dt_bias,
                    a: w.a,
                    tp: s.tp,
                    n: nr,
                    ba_stride: 64,
                },
            );
            r.barrier();
            r.dispatch(
                &pf.gdn_scan,
                [32, 1, 1],
                &GdnScanArgs {
                    s: state,
                    qkv: s.qkv,
                    ba: s.ba,
                    dt_bias: w.dt_bias,
                    a: w.a,
                    tp: s.tp,
                    o: s.o,
                    n: nr,
                    ba_stride: 64,
                    n_all: n,
                    pad: 0,
                },
            );
        } else {
            #[cfg(feature = "kernel-tuning")]
            if let Some([prep, scan]) = &pf.delta_prep {
                let args = PrepDeltaArgs {
                    s: state,
                    qkv: s.qkv,
                    ba: s.ba,
                    dt_bias: w.dt_bias,
                    a: w.a,
                    o: s.o,
                    scr: a.fam + bytes,
                    n: nr,
                    ba_stride: 64,
                    n_all: n,
                    pad: 0,
                };
                r.dispatch(prep, [32, n / 16, 1], &args);
                r.barrier();
                r.dispatch(scan, [8, 32, 1], &args);
            } else {
                sequential(r);
            }
            #[cfg(not(feature = "kernel-tuning"))]
            sequential(r);
        }
        r.barrier();
        // pack16 supplies zeroes beyond the last real row. Exact mat-vecs
        // bypass packing and read all four columns of their final batch.
        r.phase("gdn_norm");
        // The sequential scan no longer reads qkv here. The original pack
        // destination aliases qkv, never o or z. Exact mat-vecs require y32.
        if let Some(xtx) = &pf.xtx {
            let kernel = &xtx.norm;
            assert!(!pf.exact && !g.split && n == gemm::pad(nr));
            r.dispatch(
                kernel,
                [32, n, 1],
                &NormPackArgs {
                    o: s.o,
                    z: s.qkvz + 8192 * 4,
                    gamma: w.norm,
                    y16: s.y16,
                    eps: self.eps,
                    nr,
                },
            );
            r.barrier();
            r.phase("gdn_projection");
            self.pf_mul(r, pf, &out, n);
            return;
        }
        let rows = if pf.exact { n } else { nr };
        r.dispatch(
            &self.k.gdn.norm,
            [32, rows, 1],
            &GnormArgs {
                o: s.o,
                z: s.qkvz + 8192 * 4,
                gamma: w.norm,
                y: s.y,
                eps: self.eps,
                zs: 12288,
                qkv: 0,
                ba: 0,
                st_qkv: 0,
                st_ba: 0,
            },
        );
        r.barrier();
        g.record_pack(r, s.y, 4096, 4096, rows, s.y16, s.y16_lo);
        r.barrier();
        r.phase("gdn_projection");
        self.pf_mul(r, pf, &out, n);
    }
}

#[cfg(all(test, feature = "kernel-tuning"))]
#[test]
fn prep_fits_serving_scratch() {
    // At 2048 tokens the output fits beside the projection weights. At 4096
    // it moves into the family region, so check both sides of the transition.
    for t in [64, 1024, 2048, 4096] {
        let (_, used) = gdn_s(0, t, 0, false);
        let (_, moe) = moe_s(0, t, 0, false);
        assert!(used + t / 16 * PREP_BYTES <= moe, "{t} tokens");
    }
}
