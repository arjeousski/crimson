//! Chunked prefill (TODO 7.1–7.4): run a batch of prompt tokens through the trunk layer by layer.
//!
//! Dense projections run as f16 GEMMs ([`crate::gemm`]) — a different number format from the decode step,
//! so the result is close to, not equal to, token-by-token decoding (gate: `--test prefill`). Everything
//! else keeps the step's formulas in f32: the per-token kernels of the verify window run with grid y =
//! token, and the sequential parts (GDN delta rule, conv windows, PLE history) run over the chunk in order
//! and advance the state directly (a chunk is always part of the sequence; there is nothing to reject).
//!
//! Per-token buffers are token-major f32, as in the verify window; inputs of a GEMM also exist as f16 tiles.
//! Routed expert GEMMs group the tokens by expert and dequantize weights in shared memory.
//!
//! Per-chunk recordings size indexer grids for the current position.

use super::*;
use crate::attn::{CHUNK, N_CHUNKS, PrepArgs, ScoreArgs, SparseArgs, TOP_BLOCKS};
use crate::gdn::{GdnState, NormArgs as GnormArgs};
use crate::gemm::{self, Gemm};
use crate::moe::{CombineArgs as MoeCombineArgs, FF, N_USED, RouteArgs, SwigluArgs};
use crate::ple::EmbedArgs;

macro_rules! args {
    ($name:ident { $($f:ident : $t:ty),* $(,)? }) => {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct $name { $($f: $t),* }
        unsafe impl Args for $name {}
    };
}
mod batch;
mod chunk;
mod format;
pub use format::*;
mod layout;
mod profile;
mod rf;
mod run;
pub(super) mod survey;
#[cfg(test)]
mod tune;
use layout::*;
mod attn;
mod build;
pub use layout::PrefillPlan;
mod gdn;
mod image;
mod input;
mod mixer;
mod moe;
mod moe_dense;
mod mtp;
mod pair;
mod ple;
mod stage;
mod stage_stats;
pub(super) mod sweep;
mod xtx;
use stage::{ATTN_OUT, Stage};

/// Attention columns scored / attended per round (bounds the per-column scratch: scores, partial sums).
const ATT_ROUND: u32 = 64;
/// Bytes of one half of the decoded-weight scratch (largest set: GDN qkvz + beta/alpha).
const W_BYTES: u64 = 49 << 20;
/// `pstep` layout: word 0 = position of token 0, words 1.. = token ids; from byte `rounds_offset` one position
/// word per attention round (16 bytes apart).
fn rounds_offset(tokens: u32) -> u64 {
    (4 * (1 + u64::from(tokens.max(PF_MAX)))).next_multiple_of(16)
}
/// Largest chunk of the exact mode (`PF_EXACT=1`).
const EXACT_MAX: u32 = 64;
/// MTP fills its own cache in tiles after the trunk has finished the outer chunk.
const MTP_TILE: u32 = 1024;

args!(PreArgs {
    res: u64,
    outv: u64,
    inj: u64,
    gamma: u64,
    res_out: u64,
    xn: u64,
    scale: u64,
    xn32: u64,
    xn_lo: u64,
    eps: f32,
    pad: u32
});
args!(MidArgs {
    li: u64,
    lo: u64,
    inj: u64,
    lo32: u64,
    lo_lo: u64,
    stride: u32,
    nseg: u32,
    seg: u32,
    pad: u32
});
args!(PostArgs {
    res: u64,
    scale: u64,
    gamma: u64,
    g: u64,
    mixed: u64,
    mixed16: u64,
    mixed_lo: u64
});
args!(UpMixArgs {
    a: u64,
    b: u64,
    res: u64,
    scale: u64,
    gamma: u64,
    mixed: u64,
    mixed16: u64,
    n: u32,
    n_pad: u32
});
args!(CombArgs {
    res: u64,
    outv: u64,
    inj: u64
});
args!(ConvArgs {
    qkv: u64,
    w: u64,
    win: u64,
    outv: u64,
    eps: f32,
    stride: u32
});
args!(DeltaArgs {
    s: u64,
    qkv: u64,
    ba: u64,
    dt_bias: u64,
    a: u64,
    o: u64,
    n: u32,
    ba_stride: u32,
    n_all: u32,
    pad: u32
});
args!(GdnPrepArgs {
    qkv: u64,
    ba: u64,
    dt_bias: u64,
    a: u64,
    tp: u64,
    n: u32,
    ba_stride: u32
});
args!(GdnScanArgs {
    s: u64,
    qkv: u64,
    ba: u64,
    dt_bias: u64,
    a: u64,
    tp: u64,
    o: u64,
    n: u32,
    ba_stride: u32,
    n_all: u32,
    pad: u32
});
#[cfg(feature = "kernel-tuning")]
args!(PrepDeltaArgs {
    s: u64,
    qkv: u64,
    ba: u64,
    dt_bias: u64,
    a: u64,
    o: u64,
    scr: u64,
    n: u32,
    ba_stride: u32,
    n_all: u32,
    pad: u32
});
args!(PleMixArgs {
    key: u64,
    value: u64,
    res: u64,
    nk: u64,
    nq: u64,
    nc: u64,
    vs: u64,
    xs: u64,
    eps: f32,
    pad: u32
});
args!(PleConvArgs {
    xs: u64,
    vs: u64,
    cw: u64,
    res: u64
});
args!(SortArgs {
    ids: u64,
    pair_of_slot: u64,
    slot_of_pair: u64,
    items: u64,
    slots: u32,
    max_pairs: u32,
    max_items: u32,
    pad: u32
});
args!(GatherArgs {
    x: u64,
    slot_of_pair: u64,
    dst: u64,
    lo: u64,
    stride: u32,
    pairs: u32,
    kg: u32,
    pad: u32
});
args!(ExpArgs {
    w: u64,
    w_stride: u64,
    items: u64,
    b: u64,
    c: u64,
    row_bytes: u32,
    k: u32,
    c_stride: u32,
    pad: u32,
    b_lo: u64
});
args!(ExpIArgs {
    w: u64,
    w_stride: u64,
    items: u64,
    b: u64,
    c: u64,
    row_bytes: u32,
    k: u32,
    c_stride: u32,
    pad: u32,
    b_lo: u64,
    s: u64
});
args!(DqIArgs {
    w: u64,
    dst: u64,
    par: u64,
    row_bytes: u32,
    rows: u32,
    rows_pad: u32,
    kg: u32,
    r: u32,
    pad: u32
});
args!(MulIArgs {
    a: u64,
    b: u64,
    c: u64,
    m: u32,
    n: u32,
    k: u32,
    c_stride: u32,
    par: u64,
    b_lo: u64,
    s: u64
});
args!(SubsumArgs {
    x: u64,
    dst: u64,
    stride: u32,
    pairs: u32,
    nb: u32,
    pad: u32
});

/// Scratch addresses. The sublayer families share one region (only one of them is alive at a time).
#[derive(Clone, Copy)]
struct Addrs {
    res: u64,
    xn16: u64,
    scale: u64,
    li: u64,
    lo16: u64,
    g: u64,
    mixed: u64,
    mixed16: u64,
    inj: [u64; 2],
    out: u64,
    wd: u64,
    wu: u64,
    wbig: u64,
    fam: u64,
    fam_bytes: u64,
    /// Exact mode only: f32 copies of the mixer's GEMM inputs for up to [`EXACT_MAX`] tokens.
    xn32: u64,
    lo32: u64,
    /// Lo parts of the f16 tiles (split GEMM).
    xn16_lo: u64,
    lo16_lo: u64,
    mixed16_lo: u64,
    /// f32[8192]: hidden row of the position before the chunk (MTP pass).
    hc: u64,
    /// f16[token][16][16]: sub-block means of a dense product's input (`pf_subsum`, K ≤ 4096).
    dsum: u64,
    /// Tiered cache: the stage of cold cells (TODO DC3) in family or idle mixer scratch.
    stage: Option<Stage>,
    /// Staged by the host: the token ids from word 1 on, a position word per attention round, PLE rows.
    step: u64,
    rounds: u64,
    ple: u64,
    /// What an expert batch keeps beside the residual; unused without batches.
    wide: batch::Wide,
}

pub(super) struct Prefill {
    gemm: Gemm,
    pre: Kernel,
    mid: Kernel,
    post: Kernel,
    /// The mixer's up product and `post` in one kernel (`pf_hc_upmix.comp`, TODO F14) with its shape —
    /// waves per workgroup, token tiles and element tiles per wave, grid x along the elements:
    /// `PF_HC_FUSE=WG.TN.TI.XI` (`WG.TN` = TI 1, XI 0), single f16 only; `None` = the two kernels.
    upmix: Option<(Kernel, [u32; 4])>,
    /// Gate + up + SwiGLU of the routed experts in one kernel (`gemm_expgu_iq4_xs.comp`, TODO F13):
    /// the default with single f16 where gate and up are IQ4_XS; `None` (`PF_EXP_GU=0`, split, exact
    /// mode) = two products and `swiglu_pack16`.
    exp_gu: Option<(Kernel, u32)>, // kernel and number of row tiles
    comb: Kernel,
    conv: Kernel,
    xtx: Option<xtx::Fused>,
    delta: (Kernel, u32), // kernel and number of row groups per head
    gdn_prep: Kernel,
    gdn_scan: Kernel,
    #[cfg(feature = "kernel-tuning")]
    delta_prep: Option<[Kernel; 2]>,
    ple_mix: Kernel,
    ple_conv: Kernel,
    mtp_in_batch: Option<Kernel>,
    sort: Kernel,
    gather: Kernel,
    /// Sparse attention on the WMMA path for the Q8_0 cache (`pf_attn_q8.comp`).
    attn_q8: Kernel,
    /// Its form for a tiered cache (`HOT` = the ring), used unless the chunk is shallow (TODO T3).
    attn_q8_ring: Option<Kernel>,
    /// Two columns per tile (TODO D2), the default on the Q8_0 cache; `PF_ATTN_PAIR=0` = the kernels above.
    pair: Option<pair::Pair>,
    /// `pf_stage` (TODO DC3) for the WMMA path (`PF_ATTN_WMMA=1`, no pair): the same kernel `Pair`
    /// carries, built standalone so deep chunks can stage cold cells without the pair attend kernels
    /// (XT76). Unused when `pair` is present (its own copy dispatches).
    stage_k: Option<Kernel>,
    /// Not `PF_ATTN_WMMA=1` (or exact mode): the step's `attn_sparse`. The WMMA kernel matches it to 2.5e-7
    /// but is no faster yet (37.8 vs 39 ms per chunk, TODO 7.7), so it is opt-in.
    attn_f32: bool,
    /// The indexer scores of a round as one WMMA product (`pf_attn_score.comp`, TODO F6) with split
    /// queries (the default: the gates read the same as with `attn_score`) or single-f16 queries
    /// (`PF_ATTN_SCORE=f16`: misses `prefill_vs_steps`); `None` (`PF_ATTN_SCORE=0`, exact mode) = the
    /// step's `attn_score`, a grid row per column.
    score_mm: Option<bool>,
    /// Expert GEMM by weight type.
    exp: Vec<(GgmlType, Kernel)>,
    /// The same kernels without the lo products, for `PF_SINGLE=exp_gu` / `exp_down` (TODO F18).
    exp1: Vec<(GgmlType, Kernel)>,
    /// Routed experts with exact weights in two products (TODO X1), the default with split operands;
    /// `None` (`PF_INT2=0`, or `PF_F16=1`) = the three split products / one f16 product of `exp`.
    exp_int: Option<ExpInt>,
    /// Dense Q5_K products of the families that ask for it take `exp_int`'s two-product kernels
    /// (`PF_INT2_OFF=dense` turns it off).
    dense2: bool,
    /// `PF_MOE_MV=1` or exact mode: routed experts through the f32 mat-vec.
    moe_mv: bool,
    /// The routed experts' inputs have lo tiles, and the scratch is laid out for split operands. Differs
    /// from `gemm.split` only with `PF_F16=dense`.
    exp_split: bool,
    pub(super) buf: Buffer,
    /// XT28 experiment (`MOE_UNIFY_ARENA=1`): `buf` aliases the MoeCache pool - never free it.
    pub(super) arena_alias: bool,
    /// Debug (`PF_EXACT=1`): every GEMM runs as exact f32 mat-vecs (4 tokens per dispatch) instead, so
    /// the chunk differs from token-by-token decoding only by the order of f32 sums.
    exact: bool,
    /// Position and token ids (BAR).
    pstep: Buffer,
    /// f32[tokens of a batch][2048] host-gathered PLE embeddings (BAR).
    ple_emb: Buffer,
    a: Addrs,
    /// Image cells (TODO V6): built with the first image chunk; `img_on` = the chunk being recorded has some.
    img: Option<image::PfImg>,
    img_on: bool,
    /// Deep chunks stage their cold cells (TODO DC3): `PF_STAGE=0` = off ([`Decoder::set_pf_stage`]).
    stage_on: bool,
    stage_samples: Option<usize>,
    /// Kernels of the expert batches; `None` = a call takes one chunk.
    batch: Option<batch::Kernels>,
    /// The end of the batch being recorded ([`tier::ring_end`]): all of its chunks read the ring cells
    /// that stay valid until its last write.
    ring_end: Option<u32>,
}

/// Kernels of the two-product expert GEMMs.
struct ExpInt {
    /// Q4_K (down): integers per super-block and a min term (`inc/gemm_expi.glsl`).
    q4_k: Kernel,
    /// Sub-block sums for the min term (`pf_subsum.comp`).
    subsum: Kernel,
    /// IQ4_XS (gate, up): table values with a scale per sub-block (`inc/gemm_exps.glsl`).
    iq4_xs: Kernel,
    /// Dense Q5_K products: integer tiles with their scales (`dqi_q5_k.comp`) and the two-product GEMM
    /// (`gemm_f16i.comp`) for the wave tiles of [`DENSE_TILES`].
    dq5: Kernel,
    mul5: [Kernel; 3],
}
/// Wave tiles [`gemm::wave_tile`] can give a split product.
const DENSE_TILES: [(u32, u32); 3] = [(2, 4), (2, 2), (1, 1)];

/// One product of a chunk: weights (type, address, K, rows), their decoded tiles `wt`, the input as f16
/// tiles `x16` and as f32 `x32` (`xs` floats per token), the output `c` (`cs` floats per token).
/// `role` is the label of its `gemm_f16` dispatch in a timed recording.
struct Prod {
    role: &'static str,
    ty: GgmlType,
    w: u64,
    k: u32,
    rows: u32,
    wt: u64,
    x16: u64,
    x16_lo: u64,
    x32: u64,
    xs: u32,
    c: u64,
    cs: u32,
}
