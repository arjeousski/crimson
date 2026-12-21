//! Q8 WMMA prefill. Pair queries only while the visible blocks form a dense prefix.
//! Once top-k can omit blocks, merging a neighbor's selection changes which cells
//! share a 128-cell partial, even when those extra cells are masked before softmax.
//! Use each query's own ordered selection then. The independent-prefill feature
//! forces that path even for dense rounds. The causal-prefill experiment
//! pairs only fully shared partials and computes each boundary separately.

use super::*;

pub(super) const PARTIALS: u32 = crate::attn::MAX_CELLS.div_ceil(128);

/// The last query sees `end / 4` complete blocks plus up to three tail cells.
fn dense_round(end: u32) -> bool {
    end / 4 <= TOP_BLOCKS
}

/// Only dense rounds run the union. One bitmap needs at most TOP_BLOCKS
/// complete blocks plus a tail. Preserve existing aligned specializations
/// while bounding shared storage at 16 KiB + 32 B even at 1M.
fn union_words(ctx: u32) -> u32 {
    const { assert!(TOP_BLOCKS < 2048 * 32) };
    ctx.div_ceil(128).clamp(1, 2048)
}

/// u32 words per pair in the union scratch (`USTRIDE` of both kernels).
const USTRIDE: u64 = 1028;
/// Bytes of the union scratch of a round.
pub(super) const UNION_BYTES: u64 = ATT_ROUND as u64 / 2 * USTRIDE * 4;

#[repr(C)]
#[derive(Clone, Copy)]
struct UnionArgs {
    step: u64,
    sel: u64,
    nsel: u64,
    u: u64,
    sel_stride: u32,
    cols: u32,
}
unsafe impl Args for UnionArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct PairArgs {
    step: u64,
    u: u64,
    q: u64,
    kc: u64,
    vc: u64,
    part: u64,
    scale: f32,
    cols: u32,
    kh: u64,
    vh: u64,
    smap: u64,
    sk: u64,
    sv: u64,
    slots: u32,
    ring_end: u32,
}
unsafe impl Args for PairArgs {}
args!(MappedArgs {
    base: PairArgs,
    pin: u32,
    layer: u32
});

#[repr(C)]
#[derive(Clone, Copy)]
struct ProbeArgs {
    base: PairArgs,
    direct: u64,
}
// Same scalar layout as the production arguments, plus the diagnostic counter pointer.
const _: () = assert!(size_of::<PairArgs>() == 104 && size_of::<ProbeArgs>() == 112);
unsafe impl Args for ProbeArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct StageArgs {
    ring_end: u32,
    pad: u32,
    sel: u64,
    map: u64,
    count: u64,
    sk: u64,
    sv: u64,
    kh: u64,
    vh: u64,
    sel_stride: u32,
    slots: u32,
}
unsafe impl Args for StageArgs {}

struct Dense {
    union: Option<Kernel>,
    attn: Kernel,
}

pub(super) struct Local {
    pub(super) pin: u32,
    pub(super) dense: Kernel,
    pub(super) k: u64,
    pub(super) v: u64,
    pub(super) prep: Kernel,
    pub(super) read: Kernel,
}

pub(super) struct Pair {
    pub(super) local: Option<Local>,
    dense: Option<Dense>,
    attn: Kernel,
    /// Independent queries for a tiered cache (`HOT` = the ring), used unless the chunk is shallow.
    ring: Option<Kernel>,
    /// `pf_stage` for a tiered cache (TODO DC3).
    stage: Option<Kernel>,
    pub(super) stats: Option<stage_stats::Stats>,
}

impl Pair {
    /// `None` with `PF_ATTN_PAIR=0`, `PF_ATTN_WMMA=1` or in exact mode. `hot` as for [`Prefill::new`].
    pub(super) fn new(gpu: &Gpu, ctx: u32, hot: u32, xn32: u64) -> Result<Option<Pair>> {
        let is = |n: &str, v: &str| std::env::var(n).is_ok_and(|x| x == v);
        if is("PF_ATTN_PAIR", "0") || is("PF_ATTN_WMMA", "1") || is("PF_EXACT", "1") {
            return Ok(None);
        }
        let words = union_words(ctx);
        let (name, spv) = ("pf_attn_independent", kernels::PF_ATTN_INDEPENDENT);
        let dense = if cfg!(feature = "independent-prefill") {
            None
        } else if cfg!(feature = "causal-prefill") {
            Some(Dense {
                union: None,
                attn: gpu.kernel("pf_attn_causal", kernels::XP_PF_ATTN_CAUSAL, 32, &[0, 0])?,
            })
        } else {
            Some(Dense {
                union: Some(gpu.kernel("pf_pair_union", kernels::PF_PAIR_UNION, 32, &[words])?),
                attn: gpu.kernel("pf_attn_pair", kernels::PF_ATTN_PAIR, 32, &[0, 0])?,
            })
        };
        Ok(Some(Pair {
            local: None,
            dense,
            attn: gpu.kernel(name, spv, 32, &[0, 0])?,
            ring: (hot != 0)
                .then(|| gpu.kernel(name, spv, 32, &[0, hot]))
                .transpose()?,
            stage: (hot != 0)
                .then(|| gpu.kernel("pf_stage", kernels::PF_STAGE, 32, &[hot]))
                .transpose()?,
            stats: stage_stats::Stats::new(gpu, ctx, hot, xn32)?,
        }))
    }

    pub(super) fn kernels(self) -> impl Iterator<Item = Kernel> {
        std::iter::once(self.attn)
            .chain(
                self.local
                    .into_iter()
                    .flat_map(|l| [l.prep, l.read, l.dense]),
            )
            .chain(
                self.dense
                    .into_iter()
                    .flat_map(|d| d.union.into_iter().chain([d.attn])),
            )
            .chain(self.ring)
            .chain(self.stage)
            .chain(self.stats.into_iter().flat_map(stage_stats::Stats::kernels))
    }

    /// The `pf_stage` kernel of the pair (tiered caches only).
    pub(super) fn stage_kernel(&self) -> Option<&Kernel> {
        self.stage.as_ref()
    }

    // `pf_stage` dispatch lives in `record_stage_k` below (XT76): the WMMA path has no pair.

    /// The sparse attention of `cols` columns of a round: the selection `sel` / `nsel` (column stride
    /// `TOP_BLOCKS + 4`) and the queries `q` [cols][4096] → `part` [cols][16][PARTIALS][258]. `uni` is
    /// [`UNION_BYTES`] of scratch; `deep` = the ring form on a tiered cache; `stage`: the cold cells
    /// `pf_stage` put on the card (TODO DC3).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &self,
        r: &mut Recorder,
        cache: &AttnCache,
        ia: usize,
        deep: bool,
        step: u64,
        end: u32,
        ring_end: u32,
        sel: u64,
        q: u64,
        uni: u64,
        part: u64,
        cols: u32,
        stage: Option<&Stage>,
    ) {
        const { assert!(TOP_BLOCKS == 512 && PARTIALS <= N_CHUNKS) };
        // Ring selection is stateful (hysteresis, restores and paired
        // submissions). While all cells are resident at their original
        // addresses, use the same reduction order on both paths. After
        // a wrap, only the independent kernel understands cold addresses.
        let dense = self.dense.as_ref().filter(|_| {
            dense_round(end) && (!deep || self.ring.is_none() || ring_end <= cache.hot)
        });
        let (attn, tiles, records, groups) = if let Some(d) = dense {
            let pairs = cols.div_ceil(2);
            if let Some(union) = &d.union {
                r.phase("union");
                r.dispatch(
                    union,
                    [pairs, 1, 1],
                    &UnionArgs {
                        step,
                        sel,
                        nsel: sel + TOP_BLOCKS as u64 * 4,
                        u: uni,
                        sel_stride: TOP_BLOCKS + 4,
                        cols,
                    },
                );
                r.barrier();
                (&d.attn, pairs, uni, PARTIALS)
            } else {
                // No union records on dense prefixes. One extra workgroup
                // writes the second query's boundary into its usual slot.
                (&d.attn, pairs, sel, PARTIALS + 1)
            }
        } else {
            let kernel = self.ring.as_ref().filter(|_| deep).unwrap_or(&self.attn);
            (kernel, cols, sel, PARTIALS)
        };
        let (kc, vc) = (cache.k(), cache.v());

        let (attn, kc, vc) = match &self.local {
            Some(view) => {
                assert!(stage.is_none() && self.stats.is_none());
                (
                    if dense.is_some() {
                        &view.dense
                    } else {
                        &view.read
                    },
                    view.k,
                    view.v,
                )
            }
            None => (attn, kc, vc),
        };
        let args = PairArgs {
            step,
            u: records,
            q,
            kc,
            vc,
            part,
            scale: 1.0 / 16.0,
            cols,
            kh: cache.hk(),
            vh: cache.hv(),
            smap: stage.map_or(0, |s| s.map),
            sk: stage.map_or(0, |s| s.sk),
            sv: stage.map_or(0, |s| s.sv),
            slots: stage.map_or(0, |s| s.slots),
            ring_end,
        };
        let grid = [groups, 2 * tiles, 1];
        r.phase(match attn.name {
            "pf_attn_pair" | "sweep_pair" => "pair",
            "pf_attn_causal" => "causal",
            _ => "independent",
        });
        r.section("dc3_start");
        if let Some(local) = &self.local {
            r.dispatch(
                attn,
                grid,
                &MappedArgs {
                    base: args,
                    pin: local.pin,
                    layer: ia as u32,
                },
            );
        } else if deep
            && dense.is_none()
            && let Some((probe, direct)) = self.stats.as_ref().and_then(stage_stats::Stats::probe)
        {
            r.dispatch(probe, grid, &ProbeArgs { base: args, direct });
            r.section("dc3_probe");
        } else {
            r.dispatch(attn, grid, &args);
            r.section(attn.name);
        }
    }
}

/// `pf_stage` dispatch with an explicit kernel (XT76): the WMMA path has no `Pair` to carry it.
pub(super) fn record_stage_k(
    r: &mut Recorder,
    k: &Kernel,
    cache: &AttnCache,
    ring_end: u32,
    sel: u64,
    cols: u32,
    st: &Stage,
) {
    r.dispatch(
        k,
        [cols, 1, 1],
        &StageArgs {
            ring_end,
            pad: 0,
            sel,
            map: st.map,
            count: st.count,
            sk: st.sk,
            sv: st.sv,
            kh: cache.hk(),
            vh: cache.hv(),
            sel_stride: TOP_BLOCKS + 4,
            slots: st.slots,
        },
    );
}

#[test]
fn union_covers_dense_tail_within_shared_memory_limit() {
    // pf_pair_union.comp declares bm[2 * WORDS] and wsum[8].
    for ctx in [
        1, 127, 128, 129, 2048, 2051, 131072, 262144, 393216, 524288, 786432, 1048576,
    ] {
        let words = union_words(ctx);
        let last = ctx.min(4 * TOP_BLOCKS + 3);
        assert!(dense_round(last));
        assert!(words * 32 >= last.div_ceil(4));
        assert!((words * 2 + 8) * 4 <= 65536);
    }
    assert_eq!(union_words(1048576), 2048);
}

#[test]
fn first_sparse_round() {
    assert!(dense_round(2048));
    assert!(dense_round(2051)); // 512 complete blocks and three tail cells
    assert!(!dense_round(2052)); // 513 complete blocks, at least one omitted
    assert!(!dense_round(262144));
}
