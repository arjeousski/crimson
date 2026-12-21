//! Mixture of experts, decode (one token) (TODO 4.8, `research/01` §7).
//!
//! logits = W_router x (256, f32);  p = softmax(logits);  top-8 by p (lower index on ties);
//! w_n = p_n / max(Σ p_sel, 2^-14);  y_n = W_down,e · (silu(W_gate,e x) ⊙ W_up,e x)
//! shared: s = W_sh_down · (silu(W_sh_gate x) ⊙ W_sh_up x);  out = Σ w_n y_n + sigmoid(w_sg · x) s
//!
//! The selected expert ids stay on the device: the expert mat-vecs read them as data
//! ([`crate::matvec::Batch`] with `ids`), so a recorded command buffer replays for every token.
//! v0 is unfused: 12 dispatches, 5 barriers.

use crate::matvec::{Batch, MatVec};
use crate::weights::{DeviceTensor, DeviceWeights};
use gguf::GgmlType;
use gpu::{Args, Gpu, Kernel, Recorder, Result, kernels};

pub const N_EXPERT: u64 = 256;
pub const N_USED: u32 = 8;
pub const FF: u32 = 512;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RouteArgs {
    pub(crate) logits: u64,
    pub(crate) ids: u64,
    pub(crate) wts: u64,
}
unsafe impl Args for RouteArgs {}

/// XT71 `moe_check` push constants: routing ids, on-device slot map (slot+1, 0 = absent),
/// on-device freq counters, last-touch ticks, step-buffer tick source, per-slot recency
/// stamps (XT72 v3), miss buffer ([count, unique, miss ids…]), layer, id count, freq
/// half-life in rounds (0 = no decay).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CheckArgs {
    pub(crate) ids: u64,
    pub(crate) map: u64,
    pub(crate) freq: u64,
    pub(crate) last: u64,
    pub(crate) tick: u64,
    pub(crate) last_used: u64,
    pub(crate) miss: u64,
    pub(crate) layer: u32,
    pub(crate) n: u32,
    pub(crate) halflife: u32,
}
unsafe impl Args for CheckArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SwigluArgs {
    pub(crate) g: u64,
    pub(crate) u: u64,
    pub(crate) h: u64,
    pub(crate) n: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for SwigluArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CombineArgs {
    pub(crate) ys: u64,
    pub(crate) wts: u64,
    pub(crate) sh: u64,
    pub(crate) sg: u64,
    pub(crate) out: u64,
    pub(crate) sg_stride: u32,
    pub(crate) pad: u32,
    /// u32 per slot: its row in `ys`, or 0 = in place.
    pub(crate) map: u64,
}
unsafe impl Args for CombineArgs {}

/// One weight matrix: type, address, and (for expert tensors) bytes per expert.
#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub ty: GgmlType,
    pub addr: u64,
    pub stride: u64,
}

impl Mat {
    fn of(t: &DeviceTensor) -> Mat {
        let n = if t.dims.len() == 3 { t.dims[2] } else { 1 };
        assert_eq!(t.bytes % n, 0);
        Mat {
            ty: t.ty,
            addr: t.addr,
            stride: t.bytes / n,
        }
    }
}

/// Device addresses and types of one MoE layer's weights.
#[derive(Clone, Copy, Debug)]
pub struct MoeW {
    pub(crate) gu_host: bool,
    pub(crate) down_host: bool,
    /// f32 256 × 2048.
    pub router: Mat,
    /// 256 experts × 512 × 2048.
    pub gate: Mat,
    pub up: Mat,
    /// 256 experts × 2048 × 512.
    pub down: Mat,
    /// 1 × 2048.
    pub sh_gate_inp: Mat,
    /// 512 × 2048.
    pub sh_gate: Mat,
    pub sh_up: Mat,
    /// 2048 × 512.
    pub sh_down: Mat,
}

impl MoeW {
    /// `prefix` = `blk.N`, N ≤ 40 (block 40 = the MTP block, same tensor names).
    pub fn from_weights(w: &DeviceWeights, prefix: &str) -> MoeW {
        let get = |s: &str, dims: &[u64]| {
            let t = w
                .get(&format!("{prefix}.{s}.weight"))
                .unwrap_or_else(|| panic!("{prefix}.{s}"));
            assert_eq!(t.dims, dims, "{prefix}.{s}");
            Mat::of(t)
        };
        let router = get("ffn_gate_inp", &[2048, 256]);
        assert_eq!(router.ty, GgmlType::F32);
        MoeW {
            down_host: w
                .get(&format!("{prefix}.ffn_down_exps.weight"))
                .unwrap()
                .heap
                == gpu::Heap::Host,
            gu_host: ["gate", "up"].iter().all(|kind| {
                w.get(&format!("{prefix}.ffn_{kind}_exps.weight"))
                    .unwrap()
                    .heap
                    == gpu::Heap::Host
            }),
            router,
            gate: get("ffn_gate_exps", &[2048, 512, 256]),
            up: get("ffn_up_exps", &[2048, 512, 256]),
            down: get("ffn_down_exps", &[512, 2048, 256]),
            sh_gate_inp: get("ffn_gate_inp_shexp", &[2048]),
            sh_gate: get("ffn_gate_shexp", &[2048, 512]),
            sh_up: get("ffn_up_shexp", &[2048, 512]),
            sh_down: get("ffn_down_shexp", &[512, 2048]),
        }
    }
}

/// Scratch for one MoE evaluation (device addresses, 16-byte aligned). For a window of `cols` columns
/// every buffer holds `cols` copies back to back (`sgate`: one float per column, 4 fit).
#[derive(Clone, Copy, Debug)]
pub struct MoeScratch {
    /// f32[256]
    pub logits: u64,
    /// u32[8]
    pub ids: u64,
    /// f32[8]
    pub wts: u64,
    /// f32[8 × 512] routed gate, up, and swiglu outputs
    pub g: u64,
    pub u: u64,
    pub h: u64,
    /// f32[8 × 2048] routed expert outputs
    pub ys: u64,
    /// f32[512] shared gate, up, swiglu
    pub sg: u64,
    pub su: u64,
    pub sh: u64,
    /// f32[2048] shared expert output
    pub sy: u64,
    /// f32[1] shared expert gate logit (16 bytes reserved)
    pub sgate: u64,
}

impl MoeScratch {
    pub const BYTES: [u64; 12] = [
        256 * 4,
        8 * 4,
        8 * 4,
        8 * 512 * 4,
        8 * 512 * 4,
        8 * 512 * 4,
        8 * 2048 * 4,
        512 * 4,
        512 * 4,
        512 * 4,
        2048 * 4,
        16,
    ];
}

#[cfg(feature = "kernel-tuning")]
mod tune;

pub struct MoeKernels {
    #[cfg(feature = "kernel-tuning")]
    trials: tune::Routes,
    pub(crate) route: Kernel,
    pub(crate) swiglu: Kernel,
    /// `swiglu` writing f16 tiles for the prefill GEMM (`swiglu_pack16.comp`, TODO F11).
    pub(crate) swiglu_pack: Kernel,
    pub(crate) combine: Kernel,
    /// XT71 device-side residency check (see `kernels/moe_check.comp`).
    pub(crate) check: Kernel,
}

impl MoeKernels {
    pub fn new(gpu: &Gpu) -> Result<MoeKernels> {
        Ok(MoeKernels {
            #[cfg(feature = "kernel-tuning")]
            trials: tune::Routes::new(gpu)?,
            route: gpu.kernel("moe_route", kernels::MOE_ROUTE, 32, &[])?,
            swiglu: gpu.kernel("swiglu", kernels::SWIGLU, 32, &[])?,
            swiglu_pack: gpu.kernel("swiglu_pack16", kernels::SWIGLU_PACK16, 32, &[])?,
            combine: gpu.kernel("moe_combine", kernels::MOE_COMBINE, 32, &[])?,
            check: gpu.kernel("moe_check", kernels::MOE_CHECK, 32, &[])?,
        })
    }

    fn swiglu(&self, r: &mut Recorder<'_>, g: u64, u: u64, h: u64, n: u32) {
        assert_eq!(n % 256, 0);
        r.dispatch(
            &self.swiglu,
            [n / 256, 1, 1],
            &SwigluArgs { g, u, h, n, pad: 0 },
        );
    }

    /// Records the MoE block for one token: reads `x` [2048], writes `out` [2048].
    /// Ends with the `out` write; the caller places the barrier before consumers.
    pub fn record(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &MoeW,
        s: &MoeScratch,
        x: u64,
        out: u64,
    ) {
        self.record_cols(r, mv, w, s, x, out, 1)
    }

    /// [`MoeKernels::record`] for `cols` columns (1..=4, verify window, TODO 6.3): `x` and `out` are
    /// [cols][2048] and every scratch buffer holds `cols` copies back to back. The router and the shared
    /// expert use multi-column matvecs. The routed row kernels unpack each selected
    /// expert once for its matching columns, preserving each slot's dot-product order.
    #[allow(clippy::too_many_arguments)]
    pub fn record_cols(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &MoeW,
        s: &MoeScratch,
        x: u64,
        out: u64,
        cols: u32,
    ) {
        self.record_parts(r, mv, w, s, x, out, cols, true, true)
    }

    /// [`MoeKernels::record_cols`] with either part left out (timing ablation, TODO B8): `routed` = router,
    /// routing and the routed experts, `shared` = the shared expert and its gate. Barriers and the
    /// combine stay; a left-out part's buffers keep their last values.
    #[allow(clippy::too_many_arguments)]
    pub fn record_parts(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &MoeW,
        s: &MoeScratch,
        x: u64,
        out: u64,
        cols: u32,
        routed: bool,
        shared: bool,
    ) {
        assert!((1..=4).contains(&cols), "1..=4 columns");
        // dense mat-vec for all columns: inputs k floats apart, outputs `rows` floats apart
        let one = |r: &mut Recorder<'_>, m: &Mat, k: u64, rows: u32, x: u64, y: u64| {
            mv.record_batch(
                r,
                m.ty,
                m.addr,
                k,
                rows,
                x,
                y,
                &Batch::cols(cols, k as u32, rows),
            )
        };
        // 1. everything that reads x
        if routed {
            one(r, &w.router, 2048, 256, x, s.logits);
        }
        if shared {
            one(r, &w.sh_gate, 2048, FF, x, s.sg);
            one(r, &w.sh_up, 2048, FF, x, s.su);
            one(r, &w.sh_gate_inp, 2048, 1, x, s.sgate);
        }
        r.barrier();
        // 2. routing; shared expert activation
        if routed {
            let route = &self.route;
            #[cfg(feature = "kernel-tuning")]
            let route = self.trials.current(route);
            r.dispatch(
                route,
                [cols, 1, 1],
                &RouteArgs {
                    logits: s.logits,
                    ids: s.ids,
                    wts: s.wts,
                },
            );
        }
        if shared {
            self.swiglu(r, s.sg, s.su, s.sh, cols * FF);
        }
        r.barrier();
        // 3. routed gate/up over the hit list; shared down
        // slot b = column b / 8, hit b % 8: reads x[b / 8], writes [b][512]
        let gu = |m: &Mat| Batch {
            slots: cols * N_USED,
            expert_cols: cols,
            ids: s.ids,
            w_stride: m.stride,
            x_stride: 2048,
            y_stride: FF,
            x_div: N_USED,
            ..Batch::ONE
        };
        if routed {
            mv.record_batch(r, w.gate.ty, w.gate.addr, 2048, FF, x, s.g, &gu(&w.gate));
            mv.record_batch(r, w.up.ty, w.up.addr, 2048, FF, x, s.u, &gu(&w.up));
        }
        if shared {
            one(r, &w.sh_down, FF as u64, 2048, s.sh, s.sy);
        }
        r.barrier();
        // 4. routed activation
        if routed {
            self.swiglu(r, s.g, s.u, s.h, cols * N_USED * FF);
        }
        r.barrier();
        // 5. routed down
        if routed {
            mv.record_batch(
                r,
                w.down.ty,
                w.down.addr,
                FF as u64,
                2048,
                s.h,
                s.ys,
                &Batch {
                    slots: cols * N_USED,
                    expert_cols: cols,
                    ids: s.ids,
                    w_stride: w.down.stride,
                    x_stride: FF,
                    y_stride: 2048,
                    ..Batch::ONE
                },
            );
        }
        r.barrier();
        // 6. weighted sum + gated shared expert
        r.dispatch(
            &self.combine,
            [8, cols, 1],
            &CombineArgs {
                ys: s.ys,
                wts: s.wts,
                sh: s.sy,
                sg: s.sgate,
                out,
                sg_stride: 1,
                pad: 0,
                map: 0,
            },
        );
    }

    /// First half of a split MoE block (for cached/spilled layers): router, `moe_route`, and the
    /// entire shared expert (`sh_gate`, `sh_up`, `sh_gate_inp`, `swiglu`, `sh_down`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_route_and_shared(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &MoeW,
        s: &MoeScratch,
        x: u64,
        cols: u32,
        routed: bool,
        shared: bool,
    ) {
        assert!((1..=4).contains(&cols), "1..=4 columns");
        let one = |r: &mut Recorder<'_>, m: &Mat, k: u64, rows: u32, x: u64, y: u64| {
            mv.record_batch(
                r,
                m.ty,
                m.addr,
                k,
                rows,
                x,
                y,
                &Batch::cols(cols, k as u32, rows),
            )
        };
        if routed {
            one(r, &w.router, 2048, 256, x, s.logits);
        }
        if shared {
            one(r, &w.sh_gate, 2048, FF, x, s.sg);
            one(r, &w.sh_up, 2048, FF, x, s.su);
            one(r, &w.sh_gate_inp, 2048, 1, x, s.sgate);
        }
        r.barrier();
        if routed {
            r.dispatch(
                &self.route,
                [cols, 1, 1],
                &RouteArgs {
                    logits: s.logits,
                    ids: s.ids,
                    wts: s.wts,
                },
            );
        }
        if shared {
            self.swiglu(r, s.sg, s.su, s.sh, cols * FF);
            r.barrier();
            one(r, &w.sh_down, FF as u64, 2048, s.sh, s.sy);
        }
        r.barrier();
    }

    /// XT71: device-side residency check over the just-routed `ids` (one workgroup):
    /// counts freq by atomic add and appends absent experts to the host-visible miss
    /// buffer. Caller barriers after `record_route_and_shared` (needs ids written).
    #[allow(clippy::too_many_arguments)]
    pub fn record_check(
        &self,
        r: &mut Recorder<'_>,
        ids: u64,
        map: u64,
        freq: u64,
        last: u64,
        tick: u64,
        last_used: u64,
        miss: u64,
        layer: u32,
        n: u32,
        halflife: u32,
    ) {
        assert!((1..=32).contains(&n), "check ids 1..=32");
        r.dispatch(
            &self.check,
            [1, 1, 1],
            &CheckArgs {
                ids,
                map,
                freq,
                last,
                tick,
                last_used,
                miss,
                layer,
                n,
                halflife,
            },
        );
    }

    /// Second half of a split MoE block: routed `gate`/`up`/`swiglu`/`down` + `moe_combine`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_routed_and_combine(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &MoeW,
        s: &MoeScratch,
        x: u64,
        out: u64,
        cols: u32,
        routed: bool,
    ) {
        assert!((1..=4).contains(&cols), "1..=4 columns");
        let gu = |m: &Mat| Batch {
            slots: cols * N_USED,
            expert_cols: cols,
            ids: s.ids,
            w_stride: m.stride,
            x_stride: 2048,
            y_stride: FF,
            x_div: N_USED,
            ..Batch::ONE
        };
        if routed {
            mv.record_batch(r, w.gate.ty, w.gate.addr, 2048, FF, x, s.g, &gu(&w.gate));
            mv.record_batch(r, w.up.ty, w.up.addr, 2048, FF, x, s.u, &gu(&w.up));
            r.barrier();
            self.swiglu(r, s.g, s.u, s.h, cols * N_USED * FF);
            r.barrier();
            mv.record_batch(
                r,
                w.down.ty,
                w.down.addr,
                FF as u64,
                2048,
                s.h,
                s.ys,
                &Batch {
                    slots: cols * N_USED,
                    expert_cols: cols,
                    ids: s.ids,
                    w_stride: w.down.stride,
                    x_stride: FF,
                    y_stride: 2048,
                    ..Batch::ONE
                },
            );
            r.barrier();
        }
        r.dispatch(
            &self.combine,
            [8, cols, 1],
            &CombineArgs {
                ys: s.ys,
                wts: s.wts,
                sh: s.sy,
                sg: s.sgate,
                out,
                sg_stride: 1,
                pad: 0,
                map: 0,
            },
        );
    }

    pub fn destroy(self, gpu: &Gpu) {
        #[cfg(feature = "kernel-tuning")]
        self.trials.destroy(gpu);
        for k in [self.route, self.swiglu, self.swiglu_pack, self.combine] {
            gpu.destroy_kernel(k);
        }
    }
}
