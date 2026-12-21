//! Full-attention layer with the sparse block indexer, decode (one token) (TODO 4.9, `research/01` §6).
//!
//! qf = W_q x (8192: per head q 256 | gate 256), kf = W_k x (512), vf = W_v x (512),
//! ikf = W_ik x (128), iqf = W_iq x (512)
//! prep:   q = rope(rms_norm(q) · q_norm), k likewise → K/V cache cell `pos` (f16);
//!         indexer q = rope(rms_norm · iq_norm); raw indexer key → 8-entry ring (f16); when `pos` closes
//!         block b: pooled[b] = f16(rope_{4b}(rms_norm(mean of 4 raw keys) · ik_norm))
//! score:  s[b] = Σ_hh relu(iq_hh · pooled[b]) / sqrt(128) for the nv = (pos + 1) / 4 complete blocks
//! top-k:  the 512 best blocks (all if nv ≤ 512), lower index on ties, ascending
//! attend: cells of the selected blocks + the tail nv·4 ..= pos; softmax(q·k / 16) · v per head (GQA 8:1),
//!         split over chunks of cells and merged; o = attn · sigmoid(gate); result = W_out o
//!
//! v0 is unfused: 11 dispatches (5 projections, prep, score, top-k, sparse, combine, output), 6 barriers.
//! The position comes from the step buffer, so the recorded commands replay for every token.

use crate::matvec::MatVec;
use crate::weights::DeviceWeights;
use gguf::GgmlType;
use gpu::{Args, Gpu, Kernel, Recorder, Result, kernels};

mod record;
mod score;
mod slots;
mod sparse;
pub use record::*;
pub use slots::{SLOTS_MIN, kv_slots};
pub use sparse::{shallow_limit, shallow_next};

/// At position zero there is no previous submission in this history.
/// Otherwise a minimum-size ring can never return to the plain kernels
/// after wrapping, making a fresh prompt depend on its predecessor.
pub(crate) fn shallow_for_write(now: bool, hot: u32, pos: u32, n: u32) -> bool {
    shallow_next(now || pos == 0, hot, pos + n)
}

/// Blocks kept by the indexer (`idx_top_k / compress_ratio` = 2048 / 4).
pub const TOP_BLOCKS: u32 = 512;
/// Cells attended per token at most: 512 blocks × 4 + a tail of ≤ 3.
pub const MAX_CELLS: u32 = TOP_BLOCKS * 4 + 3;
/// Cells per `attn_sparse` workgroup.
pub const CHUNK: u32 = 64;
/// Chunks per head (fixed, so the dispatch never depends on the position).
pub const N_CHUNKS: u32 = MAX_CELLS.div_ceil(CHUNK);
const PART_FLOATS: u64 = 2 + 256;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PrepArgs {
    pub(crate) step: u64,
    pub(crate) qf: u64,
    pub(crate) kf: u64,
    pub(crate) vf: u64,
    pub(crate) ikf: u64,
    pub(crate) iqf: u64,
    pub(crate) qn: u64,
    pub(crate) kn: u64,
    pub(crate) iqn: u64,
    pub(crate) ikn: u64,
    pub(crate) q: u64,
    pub(crate) iq: u64,
    pub(crate) kc: u64,
    pub(crate) vc: u64,
    pub(crate) ring: u64,
    pub(crate) pooled: u64,
    pub(crate) eps: f32,
    pub(crate) rope_scale: f32,
    /// M-RoPE positions per cell ([`AttnKernels::mpos`]), 0 for the text forms.
    pub(crate) mpos: u64,
}
unsafe impl Args for PrepArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ScoreArgs {
    pub(crate) step: u64,
    pub(crate) iq: u64,
    pub(crate) pooled: u64,
    pub(crate) score: u64,
    pub(crate) scale: f32,
    pub(crate) stride: u32,
}
unsafe impl Args for ScoreArgs {}

/// `pf_attn_score.comp` (TODO F6).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ScoreMmArgs {
    pub(crate) step: u64,
    pub(crate) iq16: u64,
    pub(crate) pooled: u64,
    pub(crate) score: u64,
    pub(crate) scale: f32,
    pub(crate) stride: u32,
    pub(crate) cols: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for ScoreMmArgs {}

/// `pf_iq16.comp` (TODO F6).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Iq16Args {
    pub(crate) iq: u64,
}
unsafe impl Args for Iq16Args {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct TopkArgs {
    pub(crate) step: u64,
    pub(crate) score: u64,
    pub(crate) sel: u64,
    pub(crate) nsel: u64,
    pub(crate) k: u32,
    pub(crate) stride: u32,
}
unsafe impl Args for TopkArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SparseArgs {
    pub(crate) step: u64,
    pub(crate) sel: u64,
    pub(crate) nsel: u64,
    pub(crate) q: u64,
    pub(crate) kc: u64,
    pub(crate) vc: u64,
    pub(crate) part: u64,
    pub(crate) scale: f32,
    pub(crate) chunk: u32,
    pub(crate) sel_stride: u32,
    pub(crate) ring_end: u32,
    /// Host planes of a tiered cache ([`AttnCache::hk`]); 0 otherwise.
    pub(crate) kh: u64,
    pub(crate) vh: u64,
    /// Slot map and slot planes of a tiered cache with a slot cache (TODO T3); 0 otherwise.
    pub(crate) smap: u64,
    pub(crate) sk: u64,
    pub(crate) sv: u64,
}
unsafe impl Args for SparseArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CombineArgs {
    pub(crate) part: u64,
    pub(crate) qf: u64,
    pub(crate) o: u64,
    pub(crate) nch: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for CombineArgs {}

/// One weight matrix on the device.
#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub ty: GgmlType,
    pub addr: u64,
}

/// Device addresses and types of one attention layer's weights (`blk.N`, trunk or MTP block 40).
#[derive(Clone, Copy, Debug)]
pub struct AttnW {
    /// 8192 × 2048, q | gate interleaved per head.
    pub q: Mat,
    /// 512 × 2048
    pub k: Mat,
    /// 512 × 2048
    pub v: Mat,
    /// 2048 × 4096
    pub out: Mat,
    /// 512 × 2048 (indexer queries, 4 × 128)
    pub iq: Mat,
    /// 128 × 2048 (indexer raw key)
    pub ik: Mat,
    /// f32 [256], [256], [128], [128]
    pub q_norm: u64,
    pub k_norm: u64,
    pub iq_norm: u64,
    pub ik_norm: u64,
}

impl AttnW {
    pub fn from_weights(w: &DeviceWeights, il: usize) -> AttnW {
        let get = |s: &str, dims: &[u64]| {
            let t = w
                .get(&format!("blk.{il}.{s}"))
                .unwrap_or_else(|| panic!("blk.{il}.{s}"));
            assert_eq!(t.dims, dims, "blk.{il}.{s}");
            t
        };
        let mat = |s: &str, dims: &[u64]| {
            let t = get(s, dims);
            Mat {
                ty: t.ty,
                addr: t.addr,
            }
        };
        let f32t = |s: &str, n: u64| {
            let t = get(s, &[n]);
            assert_eq!(t.ty, GgmlType::F32, "blk.{il}.{s}");
            t.addr
        };
        AttnW {
            q: mat("attn_q.weight", &[2048, 8192]),
            k: mat("attn_k.weight", &[2048, 512]),
            v: mat("attn_v.weight", &[2048, 512]),
            out: mat("attn_output.weight", &[4096, 2048]),
            iq: mat("indexer.q_proj.weight", &[2048, 512]),
            ik: mat("indexer.k_proj.weight", &[2048, 128]),
            q_norm: f32t("attn_q_norm.weight", 256),
            k_norm: f32t("attn_k_norm.weight", 256),
            iq_norm: f32t("indexer.q_norm.weight", 128),
            ik_norm: f32t("indexer.k_norm.weight", 128),
        }
    }
}

/// KV + indexer cache of one attention layer (`research/05` §3), laid out in one block at `base`:
/// K plane, V plane, pooled indexer keys f16 `[block][128]`, raw-key ring f16 `[8][128]`. A plane is
/// F16 `[cell][2][256]` (1,024 B per cell) or, with `q8`, Q8_0 `[cell][2]{f16 d[8]; i8 q[256]}` (544 B
/// per cell: ggml's Q8_0 values, scales in front). Contents for cells ≥ the sequence length are don't-care.
///
/// Tiered (TODO T2, `hot < ctx`): the K and V planes at `base` are rings of `hot` cells (cell `c` at slot
/// `c % hot`), and `host` is a second block in host memory with both planes whole (K, then V, `ctx` cells
/// each), which the kernels read for cells that left the ring. Pooled keys and the raw-key ring stay as
/// they are, behind the two rings.
#[derive(Clone, Copy, Debug)]
pub struct AttnCache {
    pub ctx: u32,
    pub base: u64,
    pub q8: bool,
    /// Cells per plane on the card: `ctx`, or the ring's size.
    pub hot: u32,
    /// Device address of the host block of a tiered cache; 0 otherwise.
    pub host: u64,
    /// Slot cache of a tiered cache (TODO T3, `attn/slots.rs`): blocks it holds (0 = none), the
    /// device address of its header/buffer block, and optional external `sk`/`sv` planes address.
    pub slots: u32,
    pub slot: u64,
    pub slot_planes: u64,
}

/// Whether decode windows score with `attn_score_win` (one read of the pooled keys for all columns, the
/// same bits as `attn_score`; TODO Q6 / N6), as (at every depth, beyond the shallow limit of a tiered
/// cache only). The default above 131072 is the second: the scan is long enough to pay there (+1.1 %
/// at 128K, +1.5 % at 250K through the endpoint) and not on a short sequence (−0.6 % at 1.3K).
/// `ATTN_SCORE_WIN=1` = at every depth, `0` = never.
pub fn score_win(ctx: u32) -> (bool, bool) {
    match std::env::var("ATTN_SCORE_WIN") {
        Ok(v) => (v != "0", false),
        Err(_) => (false, ctx > 131072),
    }
}

mod room;
pub(crate) use room::valid_layout;
pub use room::{HOT_MIN, kv_hot, seq_room, seq_slots};

/// Fixed decode lookahead in cells. Prefill extends it to cover the whole chunk.
pub const HOT_AHEAD: u32 = 2048;

impl AttnCache {
    /// Bytes of one K or V plane cell.
    pub fn cell_bytes(q8: bool) -> u64 {
        if q8 { 544 } else { 1024 }
    }
    pub fn bytes(ctx: u32, q8: bool) -> u64 {
        let c = ctx as u64;
        2 * c * Self::cell_bytes(q8) + (c / 4) * 128 * 2 + 8 * 128 * 2
    }
    /// Card bytes of a cache whose planes hold `hot` cells (`hot == ctx`: [`AttnCache::bytes`]).
    pub fn bytes_hot(ctx: u32, q8: bool, hot: u32) -> u64 {
        2 * hot as u64 * Self::cell_bytes(q8) + (ctx as u64 / 4) * 128 * 2 + 8 * 128 * 2
    }
    /// Host bytes of a tiered cache: both planes whole.
    pub fn host_bytes(ctx: u32, q8: bool) -> u64 {
        2 * ctx as u64 * Self::cell_bytes(q8)
    }
    /// An untiered cache at `base`.
    pub fn plain(ctx: u32, base: u64, q8: bool) -> AttnCache {
        AttnCache {
            ctx,
            base,
            q8,
            hot: ctx,
            host: 0,
            slots: 0,
            slot: 0,
            slot_planes: 0,
        }
    }
    pub fn tiered(&self) -> bool {
        self.hot < self.ctx
    }
    /// The kernels' `HOT` constant: the ring's cells, 0 for an untiered cache.
    pub fn spec_hot(&self) -> u32 {
        if self.tiered() { self.hot } else { 0 }
    }
    pub fn k(&self) -> u64 {
        self.base
    }
    pub fn v(&self) -> u64 {
        self.base + self.hot as u64 * Self::cell_bytes(self.q8)
    }
    /// Host K plane of a tiered cache (0 otherwise).
    pub fn hk(&self) -> u64 {
        self.host
    }
    /// Host V plane of a tiered cache (0 otherwise).
    pub fn hv(&self) -> u64 {
        if self.tiered() {
            self.host + self.ctx as u64 * Self::cell_bytes(self.q8)
        } else {
            0
        }
    }
    pub fn pooled(&self) -> u64 {
        self.base + self.hot as u64 * 2 * Self::cell_bytes(self.q8)
    }
    pub fn ring(&self) -> u64 {
        self.pooled() + (self.ctx as u64 / 4) * 256
    }
}

/// Scratch for one attention evaluation (device addresses, 16-byte aligned). For a window of `cols`
/// columns every buffer holds `cols` copies back to back.
#[derive(Clone, Copy, Debug)]
pub struct AttnScratch {
    /// f32[8192] q | gate projections
    pub qf: u64,
    /// f32[512]
    pub kf: u64,
    /// f32[512]
    pub vf: u64,
    /// f32[128]
    pub ikf: u64,
    /// f32[512]
    pub iqf: u64,
    /// f32[4096] normed, roped queries
    pub q: u64,
    /// f32[512] normed, roped indexer queries
    pub iq: u64,
    /// f32[ctx / 4] block scores
    pub score: u64,
    /// u32[512] selected blocks, then u32 count at `sel + 2048`
    pub sel: u64,
    /// f32[16 × N_CHUNKS × 258] attention partials
    pub part: u64,
    /// f32[4096] gated attention output
    pub o: u64,
}

impl AttnScratch {
    /// Sizes in the field order above, for a cache of `ctx` cells.
    pub fn bytes(ctx: u32) -> [u64; 11] {
        [
            8192 * 4,
            512 * 4,
            512 * 4,
            128 * 4,
            512 * 4,
            4096 * 4,
            512 * 4,
            (ctx as u64 / 4) * 4,
            TOP_BLOCKS as u64 * 4 + 16,
            16 * N_CHUNKS as u64 * PART_FLOATS * 4,
            4096 * 4,
        ]
    }
    pub fn nsel(&self) -> u64 {
        self.sel + TOP_BLOCKS as u64 * 4
    }
}
