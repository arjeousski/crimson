//! Where the pieces of a chunk live in the prefill scratch.

use super::*;

/// The prefill scratch for chunks of `t` tokens (TODO B9): each region with its bytes, then the
/// candidates of the family region (one per sublayer family; the region is the largest).
#[derive(Clone, Debug)]
pub struct PrefillPlan {
    pub tokens: u32,
    pub regions: Vec<(&'static str, u64)>,
    pub families: Vec<(&'static str, u64)>,
}

impl PrefillPlan {
    pub fn bytes(&self) -> u64 {
        self.regions.iter().map(|r| r.1).sum()
    }
}

/// Bump allocation of 256-byte aligned pieces.
pub(super) struct Bump(pub(super) u64);
impl Bump {
    pub(super) fn take(&mut self, n: u64) -> u64 {
        let a = self.0;
        self.0 += n.next_multiple_of(256);
        a
    }
}

/// Expert GEMM (TODO 7.3): pair positions (each expert's run padded to 16) and work items of a full chunk.
pub(super) fn max_pairs(tokens: u32) -> u32 {
    (tokens * N_USED + 256 * 15).next_multiple_of(256)
}
pub(super) fn max_items(tokens: u32) -> u32 {
    256 + tokens * N_USED / 128
}

pub(super) const LI: u32 = 320; // pad(260): floats per token of the down(+inject) product
/// K segments of the mixer's down GEMM ([`Gemm::record_mul_seg`]); `li` holds one partial per segment.
pub(super) const DOWN_SEGS: u32 = 16;
pub(super) fn li_seg() -> u32 {
    pf_max() * LI
}

/// Scratch of one GDN layer inside the family region.
pub(super) struct GdnS {
    pub(super) qkvz: u64,
    pub(super) ba: u64,
    pub(super) qkv: u64,
    pub(super) tp: u64,
    pub(super) o: u64,
    pub(super) y: u64,
    pub(super) y16: u64,
    pub(super) y16_lo: u64,
}
pub(super) struct AttnS {
    pub(super) qf: u64,
    pub(super) kf: u64,
    pub(super) vf: u64,
    pub(super) ikf: u64,
    pub(super) iqf: u64,
    pub(super) q: u64,
    pub(super) iq: u64,
    pub(super) score: u64,
    pub(super) sel: u64,
    /// Union lists of a round's column pairs (`pair::UNION_BYTES`).
    pub(super) uni: u64,
    pub(super) part: u64,
    pub(super) o: u64,
    pub(super) o16: u64,
    pub(super) o16_lo: u64,
}
pub(super) struct MoeS {
    pub(super) logits: u64,
    pub(super) sg: u64,
    pub(super) su: u64,
    pub(super) sh: u64,
    pub(super) sh16: u64,
    pub(super) sh16_lo: u64,
    pub(super) sgate: u64,
    pub(super) ids: u64,
    pub(super) wts: u64,
    /// f32 [pair][512] (expert order; the mat-vec path uses the first T · 8 rows in slot order)
    pub(super) g: u64,
    pub(super) u: u64,
    pub(super) h: u64,
    /// f32 [pair][2048]
    pub(super) ys: u64,
    pub(super) pair_of_slot: u64,
    pub(super) slot_of_pair: u64,
    pub(super) items: u64,
    /// f16 pair tiles of the experts' input (K = 2048) and of h (K = 512)
    pub(super) x16p: u64,
    pub(super) h16: u64,
    pub(super) x16p_lo: u64,
    pub(super) h16_lo: u64,
    /// f16 [pair][FF / 256][16]: sub-block means of h for the two-product down GEMM (`pf_subsum`)
    pub(super) hsum: u64,
}
pub(super) struct PleS {
    pub(super) key: u64,
    pub(super) value: u64,
    pub(super) vs: u64,
    pub(super) xs: u64,
}

pub(super) struct MtpS {
    pub(super) cat: u64,
    pub(super) cat16: u64,
    pub(super) cat16_lo: u64,
    pub(super) mres: u64,
    pub(super) kf: u64,
    pub(super) vf: u64,
    pub(super) ikf: u64,
    pub(super) q: u64,
    pub(super) iq: u64,
}
pub(super) fn mtp_s(base: u64, t: u64, batched: bool) -> (MtpS, u64) {
    let mut b = Bump(base);
    let t = if batched {
        t.min(u64::from(MTP_TILE))
    } else {
        t
    };
    let cat_tokens = if batched {
        t.min(u64::from(EXACT_MAX))
    } else {
        t
    };
    let s = MtpS {
        cat: b.take(cat_tokens * 4 * 4096 * 4),
        cat16: b.take(gemm::x_bytes(4 * t as u32, 4096)),
        cat16_lo: b.take(gemm::x_bytes(4 * t as u32, 4096)),
        mres: b.take(t * 8192 * 4),
        kf: b.take(t * 512 * 4),
        vf: b.take(t * 512 * 4),
        ikf: b.take(t * 128 * 4),
        q: b.take(t * 4096 * 4),
        iq: b.take(t * 512 * 4),
    };
    (s, b.0 - base)
}

pub(super) fn gdn_s(base: u64, t: u64, wbig: u64, split: bool) -> (GdnS, u64) {
    let mut b = Bump(base);
    let qkv = b.take(t * 8192 * 4);
    let out_weight_bytes = gemm::w_bytes(2048, 4096) * if split { 2 } else { 1 };
    let out_bytes = t * 4096 * 4;
    let out = if out_weight_bytes + out_bytes <= W_BYTES * if split { 2 } else { 1 } {
        // DeltaNet runs after the input projections have used their weight tiles.
        wbig + out_weight_bytes
    } else {
        b.take(out_bytes)
    };
    // The norm updates the recurrence output in place. By the time we pack it,
    // the recurrence has consumed qkv and both packed tiles fit in its storage.
    let s = GdnS {
        qkvz: b.take(t * 12288 * 4),
        ba: b.take(t * 64 * 4),
        qkv,
        tp: b.take(t.div_ceil(16) * 32 * 2 * 16 * 16 * 2),
        o: out,
        y: out,
        y16: qkv,
        y16_lo: qkv + gemm::x_bytes(t as u32, 4096),
    };
    (s, b.0 - base)
}
/// A tiered cache retains all selections until the layer can stage its cold
/// blocks together. Plain attention reuses the region after every round.
pub(super) fn attn_s(base: u64, t: u64, ctx: u32, tiered: bool) -> (AttnS, u64) {
    let mut b = Bump(base);
    let rb = ATT_ROUND as u64;
    let qf = b.take(t * 8192 * 4);
    let kf = b.take(t * 4096 * 4);
    let mut kv = Bump(kf);
    let kf = kv.take(t * 512 * 4);
    let vf = kv.take(t * 512 * 4);
    let ikf = kv.take(t * 128 * 4);
    let iqf = kv.take(t * 512 * 4);
    let round = b.take((rb * (ctx as u64 / 4) * 4).max(rb * 16 * N_CHUNKS as u64 * 258 * 4));
    // Prep consumes the K/V and indexer projections before any round writes o.
    // The final pack can reuse qf. Each round consumes score before writing part.
    let s = AttnS {
        qf,
        kf,
        vf,
        ikf,
        iqf,
        q: b.take(t * 4096 * 4),
        iq: b.take(t * 512 * 4),
        score: round,
        sel: b.take(if tiered { t } else { rb } * (TOP_BLOCKS as u64 + 4) * 4),
        uni: if cfg!(feature = "causal-prefill") {
            0
        } else {
            b.take(pair::UNION_BYTES)
        },
        part: round,
        o: kf,
        o16: qf,
        o16_lo: qf + gemm::x_bytes(t as u32, 4096),
    };
    (s, b.0 - base)
}
pub(super) fn moe_weight_bytes(split: bool) -> u64 {
    let first = gemm::w_bytes(256, 2048) + 2 * gemm::w_bytes(FF, 2048) + gemm::w_bytes(1, 2048);
    (first + gemm::w_bytes(2048, FF)) * if split { 2 } else { 1 }
}

/// The routed experts' SwiGLU writes its f16 tiles itself (`swiglu_pack16.comp`, TODO F11): single f16
/// operands only; `PF_PACK_FUSE=0` = `swiglu` and `pack16` as two dispatches.
pub(super) fn exp_fuse(split: bool) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !split && *ON.get_or_init(|| !std::env::var("PF_PACK_FUSE").is_ok_and(|v| v == "0"))
}

pub(super) fn moe_s(base: u64, t: u64, wbig: u64, split: bool) -> (MoeS, u64) {
    let mut b = Bump(base);
    let pairs = max_pairs(t as u32);
    let (nu, ff, mp) = (N_USED as u64, FF as u64, pairs as u64);
    // The down product overwrites the two packed inputs after gate and up finish.
    let packed = gemm::x_bytes(pairs, 2048);
    let ys = b.take((2 * packed).max(mp * 2048 * 4));
    // Routed projections have their own tiled weight loads. The dense shared
    // expert uses only the front of the global decoded-weight scratch.
    let route_bytes = mp * ff * 4;
    let dense = moe_weight_bytes(split);
    let mut tail = Bump(wbig + dense);
    let end = wbig + W_BYTES * if split { 2 } else { 1 };
    let mut route = || {
        if route_bytes <= end - tail.0 {
            tail.take(route_bytes)
        } else {
            b.take(route_bytes)
        }
    };
    let gate = route();
    let up = route();
    // The fused SwiGLU reads gate and up while it writes the tiles: they need a place of their own.
    let h16 = if exp_fuse(split) {
        let bytes = gemm::x_bytes(pairs, FF);
        if bytes <= end - tail.0 {
            tail.take(bytes)
        } else {
            b.take(bytes)
        }
    } else {
        up
    };
    let shared_gate = b.take(t * ff * 4);
    let shared_up = b.take(t * ff * 4);
    // SwiGLU updates the gate in place. Its pack runs after the up values are dead, and
    // the two packed f16 tiles together occupy the same space as the f32 up values (the routed tiles
    // of the fused form: `h16` above).
    let s = MoeS {
        logits: b.take(t * 256 * 4),
        sg: shared_gate,
        su: shared_up,
        sh: shared_gate,
        sh16: shared_up,
        sh16_lo: shared_up + gemm::x_bytes(t as u32, FF),
        sgate: b.take(t * 64 * 4),
        ids: b.take(t * nu * 4),
        wts: b.take(t * nu * 4),
        g: gate,
        u: up,
        h: gate,
        ys,
        pair_of_slot: b.take(t * nu * 4),
        slot_of_pair: b.take(mp * 4),
        items: b.take(max_items(t as u32) as u64 * 16),
        x16p: ys,
        h16,
        x16p_lo: ys + packed,
        h16_lo: up + gemm::x_bytes(pairs, FF),
        hsum: b.take(mp * (ff / 256) * 32),
    };
    (s, b.0 - base)
}
pub(super) fn ple_s(base: u64, t: u64) -> (PleS, u64) {
    let mut b = Bump(base);
    let key = b.take(t * 8192 * 4);
    let s = PleS {
        key,
        value: b.take(t * 2048 * 4),
        // The PLE mixer reads each key into registers before writing its gated value.
        vs: key,
        xs: b.take((t + 9) * 8192 * 4),
    };
    (s, b.0 - base)
}

// Both stable sorts scan 16 slots at a time. Only the dense products need
// a 64-column tile. Keep at most one dummy token after the real hits.
pub(super) fn routed_tokens(real: u32) -> u32 {
    real.next_multiple_of(16 / N_USED)
}

#[test]
fn tail_sort_fits_dense_scratch() {
    for real in 1..=4096u32 {
        let n = routed_tokens(real);
        assert!(n == real || n == real + 1);
        assert!((n * N_USED).is_multiple_of(16));
        let padded = real.next_multiple_of(64);
        assert_eq!(gemm::pad(n), padded);
        assert!(max_pairs(n) <= max_pairs(padded));
        assert!(max_items(n) <= max_items(padded));
    }
}

#[test]
fn explicit_ring_controls_prefill_scratch() {
    // At 128K the ordinary Q8 policy is plain. At 256K it is tiered.
    // Exercise both geometries at both capacities without mutating KV_HOT.
    for ctx in [131072, 262144] {
        for n in [128, 2048] {
            let (ring, tiered) = Prefill::plan(ctx, 8192, n, n);
            let (resident, plain) = Prefill::plan(ctx, ctx, n, n);
            let (kernel, zero) = Prefill::plan(ctx, 0, n, n);
            assert!(resident.stage.is_none() && kernel.stage.is_none());
            assert_eq!(zero.families, plain.families);
            assert_eq!(zero.bytes(), plain.bytes());
            let attention =
                |plan: &PrefillPlan| plan.families.iter().find(|f| f.0 == "attention").unwrap().1;
            let extra = u64::from(n - ATT_ROUND) * u64::from(TOP_BLOCKS + 4) * 4;
            assert_eq!(attention(&tiered), attention(&plain) + extra);
            assert_eq!(attention(&tiered), attn_s(0, n.into(), ctx, true).1);
            assert_eq!(attention(&plain), attn_s(0, n.into(), ctx, false).1);
            if n == 128 {
                // Here attention determines the whole family allocation.
                assert_eq!(tiered.bytes(), plain.bytes() + extra);
            }
            if n == 2048
                && prefill_format() == PrefillFormat::F16
                && std::env::var_os("PF_STAGE_SLOTS").is_none()
            {
                let st = ring.stage.expect("the tiered F16 layout has room to stage");
                assert_eq!(st.map, ring.fam + attention(&tiered));
                assert!(st.sv + (st.sv - st.sk) <= ring.fam + ring.fam_bytes);
            }
            assert_eq!(
                Decoder::prefill_plan_for_ring(ctx, 8192, n).bytes(),
                tiered.bytes()
            );
            assert_eq!(
                Decoder::prefill_plan_for_ring(ctx, ctx, n).bytes(),
                plain.bytes()
            );
            let hot = crate::attn::kv_hot(ctx, true);
            let policy = if hot != 0 && hot < ctx { tiered } else { plain };
            assert_eq!(Decoder::prefill_plan(ctx, n).families, policy.families);
        }
    }
}

impl Decoder<'_> {
    /// Device bytes the prefill scratch takes at context `ctx` once it is allocated (`PF_MAX_TOK` and
    /// `PF_F16` as in this process).
    pub fn prefill_plan_bytes(ctx: u32) -> u64 {
        Self::prefill_batch_plan(ctx, pf_max(), pf_batch()).bytes()
    }

    /// Scratch for the default Q8 ring policy. A decoder with an explicit ring
    /// must use [`Self::prefill_plan_for_ring`] with its resolved dimensions.
    pub fn prefill_plan(ctx: u32, tokens: u32) -> PrefillPlan {
        Self::prefill_plan_for_ring(ctx, crate::attn::kv_hot(ctx, true), tokens)
    }

    /// Scratch for an admitted ring, in cells per sequence. Both a fully
    /// resident cache (`hot == ctx`) and the kernel sentinel (`hot == 0`) are plain.
    pub fn prefill_plan_for_ring(ctx: u32, hot: u32, tokens: u32) -> PrefillPlan {
        Self::prefill_batch_plan_for_ring(ctx, hot, tokens, tokens)
    }

    /// Scratch for an expert batch with the default Q8 ring policy.
    pub fn prefill_batch_plan(ctx: u32, tokens: u32, batch: u32) -> PrefillPlan {
        Self::prefill_batch_plan_for_ring(ctx, crate::attn::kv_hot(ctx, true), tokens, batch)
    }

    /// Scratch shared by placement, live allocation and memory reports.
    pub fn prefill_batch_plan_for_ring(ctx: u32, hot: u32, tokens: u32, batch: u32) -> PrefillPlan {
        Prefill::plan(ctx, hot, tokens, batch).1
    }

    /// Device bytes of the prefill scratch (0 before the first chunk).
    pub fn prefill_bytes(&self) -> u64 {
        self.pf.as_ref().map_or(0, |p| p.bytes().0)
    }
}
