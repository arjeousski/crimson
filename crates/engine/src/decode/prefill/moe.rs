//! Routed experts of a chunk.

use super::*;

/// Push constants of `swiglu_pack16.comp`.
#[repr(C)]
#[derive(Clone, Copy)]
struct SwigluPackArgs {
    g: u64,
    u: u64,
    dst: u64,
    stride: u32,
    n: u32,
    n_pad: u32,
    kg: u32,
}
unsafe impl Args for SwigluPackArgs {}

impl<'g> Decoder<'g> {
    /// MoE block of a chunk: `mixed` → `out`. Router, shared expert and gate logit are GEMMs; the routed
    /// experts run as f32 mat-vecs over the hit lists (slot = token × 8 + hit).
    pub(super) fn pf_moe(
        &self,
        r: &mut Recorder<'g>,
        pf: &Prefill,
        w: &MoeW,
        padded: u32,
        real: u32,
    ) {
        // Keep the diagnostic mat-vec batch width (including wave selection).
        let n = if pf.exact || pf.moe_mv {
            padded
        } else {
            routed_tokens(real)
        };
        let a = &pf.a;
        let (s, bytes) = moe_s(a.fam, pf_max() as u64, a.wbig, pf.exp_split);
        assert!(bytes <= a.fam_bytes);
        let (g, mv) = (&pf.gemm, &self.k.mv);
        let sd = self.pf_moe_dense(r, pf, w, &s, padded, n);
        let exp_kernel = |ty: GgmlType| pf.exp.iter().find(|e| e.0 == ty).map(|e| &e.1);
        let combine = |r: &mut Recorder<'g>, map: u64| {
            r.phase("moe_combine");
            r.dispatch(
                &self.k.moe.combine,
                [8, n, 1],
                &MoeCombineArgs {
                    ys: s.ys,
                    wts: s.wts,
                    sh: a.out,
                    sg: s.sgate,
                    out: a.out,
                    sg_stride: 64,
                    pad: 0,
                    map,
                },
            );
        };
        let kernels = (
            exp_kernel(w.gate.ty),
            exp_kernel(w.up.ty),
            exp_kernel(w.down.ty),
        );
        let (kg, ku, kd) = match kernels {
            (Some(a), Some(b), Some(c))
                if !pf.moe_mv && w.gate.stride != 0 && w.up.stride != 0 && w.down.stride != 0 =>
            {
                (a, b, c)
            }
            _ => {
                // routed experts as f32 mat-vecs over the hit lists (slot = token × 8 + hit)
                r.phase("moe_gate_up");
                let gu = |m: &crate::moe::Mat| Batch {
                    slots: n * N_USED,
                    ids: s.ids,
                    w_stride: m.stride,
                    x_stride: 2048,
                    y_stride: FF,
                    x_div: N_USED,
                    ..Batch::ONE
                };
                mv.record_batch(
                    r,
                    w.gate.ty,
                    w.gate.addr,
                    2048,
                    FF,
                    a.mixed,
                    s.g,
                    &gu(&w.gate),
                );
                mv.record_batch(r, w.up.ty, w.up.addr, 2048, FF, a.mixed, s.u, &gu(&w.up));
                r.barrier();
                self.pf_mul(r, pf, &sd, padded);
                self.pf_swiglu(r, s.g, s.u, s.h, n * N_USED * FF);
                r.barrier();
                r.phase("moe_down");
                mv.record_batch(
                    r,
                    w.down.ty,
                    w.down.addr,
                    FF as u64,
                    2048,
                    s.h,
                    s.ys,
                    &Batch {
                        slots: n * N_USED,
                        ids: s.ids,
                        w_stride: w.down.stride,
                        x_stride: FF,
                        y_stride: 2048,
                        ..Batch::ONE
                    },
                );
                r.barrier();
                combine(r, 0);
                return;
            }
        };
        // Expert GEMM (TODO 7.3): slots grouped by expert, each expert decoded once for all its tokens.
        let pairs = max_pairs(n);
        let items = max_items(n);
        r.phase("moe_sort");
        r.dispatch(
            &pf.sort,
            [1, 1, 1],
            &SortArgs {
                ids: s.ids,
                pair_of_slot: s.pair_of_slot,
                slot_of_pair: s.slot_of_pair,
                items: s.items,
                slots: n * N_USED,
                max_pairs: pairs,
                max_items: items,
                pad: 0,
            },
        );
        r.barrier();
        r.phase("moe_gather");
        r.dispatch(
            &pf.gather,
            [pairs * 128 / 256, 1, 1],
            &GatherArgs {
                x: a.mixed,
                slot_of_pair: s.slot_of_pair,
                dst: s.x16p,
                lo: if pf.exp_split { s.x16p_lo } else { 0 },
                stride: 2048,
                pairs,
                kg: 128,
                pad: 0,
            },
        );
        r.phase("moe_shared");
        self.pf_mul(r, pf, &sd, padded);
        r.barrier();
        let exp = |r: &mut Recorder<'g>,
                   k: &Kernel,
                   m: &crate::moe::Mat,
                   kk: u32,
                   rows: u32,
                   b: u64,
                   b_lo: u64,
                   c: u64| {
            r.dispatch(
                k,
                [items, rows / 64, 1],
                &ExpArgs {
                    w: m.addr,
                    w_stride: m.stride,
                    items: s.items,
                    b,
                    c,
                    row_bytes: m.ty.row_bytes(kk as u64) as u32,
                    k: kk,
                    c_stride: rows,
                    pad: 0,
                    b_lo,
                },
            )
        };
        // exact table values with a scale per sub-block, two products (TODO X1), where the type has it
        // TODO F18: this role on one f16 product while the others stay split
        let one = |role: &str, m: &crate::moe::Mat| {
            let k = pf.exp1.iter().find(|e| e.0 == m.ty).map(|e| &e.1);
            k.filter(|_| mixer::single_role(role))
        };
        let scaled = |m: &crate::moe::Mat| {
            pf.exp_int
                .as_ref()
                .filter(|_| {
                    m.ty == GgmlType::IQ4_XS && !int2_off("gu") && !mixer::single_role("exp_gu")
                })
                .map(|e| &e.iq4_xs)
        };
        // gate + up + SwiGLU in one kernel (TODO F13): the same tiles of h, no f32 gate / up
        let gu = pf.exp_gu.as_ref().filter(|_| {
            w.gate.ty == GgmlType::IQ4_XS
                && w.up.ty == GgmlType::IQ4_XS
                && w.gate.stride == w.up.stride
                && exp_fuse(pf.exp_split)
        });
        r.phase("moe_gate_up");
        if let Some((k, groups)) = gu {
            self.pf_gate_up(r, k, [items, *groups, 1], w, s.items, s.x16p, s.h16);
        } else {
            exp(
                r,
                scaled(&w.gate).or(one("exp_gu", &w.gate)).unwrap_or(kg),
                &w.gate,
                2048,
                FF,
                s.x16p,
                s.x16p_lo,
                s.g,
            );
            exp(
                r,
                scaled(&w.up).or(one("exp_gu", &w.up)).unwrap_or(ku),
                &w.up,
                2048,
                FF,
                s.x16p,
                s.x16p_lo,
                s.u,
            );
            r.barrier();
            match exp_fuse(pf.exp_split) {
                true => {
                    let n_pad = gemm::pad(pairs);
                    r.dispatch(
                        &self.k.moe.swiglu_pack,
                        [n_pad * (FF / 16) / 256, 1, 1],
                        &SwigluPackArgs {
                            g: s.g,
                            u: s.u,
                            dst: s.h16,
                            stride: FF,
                            n: pairs,
                            n_pad,
                            kg: FF / 16,
                        },
                    );
                }
                false => {
                    self.pf_swiglu(r, s.g, s.u, s.h, pairs * FF);
                    r.barrier();
                    g.record_pack_as(r, s.h, FF, FF, pairs, s.h16, s.h16_lo, pf.exp_split);
                }
            }
        }
        let int2 = pf.exp_int.as_ref().filter(|_| {
            w.down.ty == GgmlType::Q4_K && !int2_off("down") && !mixer::single_role("exp_down")
        });
        if let Some(e) = int2 {
            r.dispatch(
                &e.subsum,
                [pairs * (FF / 256) * 8 / 256, 1, 1],
                &SubsumArgs {
                    x: s.h,
                    dst: s.hsum,
                    stride: FF,
                    pairs,
                    nb: FF / 256,
                    pad: 0,
                },
            );
        }
        r.barrier();
        r.phase("moe_down");
        match int2 {
            // exact integer weights, two products (TODO X1)
            Some(e) => r.dispatch(
                &e.q4_k,
                [items, 2048 / 64, 1],
                &ExpIArgs {
                    w: w.down.addr,
                    w_stride: w.down.stride,
                    items: s.items,
                    b: s.h16,
                    c: s.ys,
                    row_bytes: w.down.ty.row_bytes(FF as u64) as u32,
                    k: FF,
                    c_stride: 2048,
                    pad: 0,
                    b_lo: s.h16_lo,
                    s: s.hsum,
                },
            ),
            None => exp(
                r,
                one("exp_down", &w.down).unwrap_or(kd),
                &w.down,
                FF,
                2048,
                s.h16,
                s.h16_lo,
                s.ys,
            ),
        }
        r.barrier();
        combine(r, s.pair_of_slot);
    }
}

/// Experiments: `PF_INT2_OFF=gu` or `=down` keeps that product on the three-product kernel.
fn int2_off(what: &str) -> bool {
    std::env::var("PF_INT2_OFF").is_ok_and(|v| v.split(',').any(|x| x == what))
}
