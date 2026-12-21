//! Allocation and release of the prefill scratch and its kernels.

use super::*;

mod free;
mod grids;

use super::format::{dense_split, mtp_batch, split};

impl Prefill {
    /// The actual ring determines attention scratch. The batch width determines
    /// how many tokens survive across the chunks of one routed expert dispatch.
    pub(super) fn plan_on(
        name: Option<&str>,
        ctx: u32,
        hot: u32,
        t: u32,
        u: u32,
    ) -> (Addrs, PrefillPlan) {
        let tiered = hot != 0 && hot < ctx;
        let attention = attn_s(0, t.into(), ctx, tiered).1;
        let tk = t;
        let t = t as u64;
        // GEMM operands in two f16 parts (near-f32 accuracy, 3× the products): the serving mode (decision
        // of 2026-12-05). PF_F16=1 = single f16 operands (1.5× faster, outside the gate of TODO 7.5).
        let ws = if split() { 2 } else { 1 };
        let families = vec![
            ("GDN", gdn_s(0, t, 0, split()).1),
            ("attention", attention),
            ("MoE", moe_s(0, t, 0, split()).1),
            ("PLE", ple_s(0, t).1),
            ("MTP", mtp_s(0, t, mtp_batch()).1),
        ];
        let fam_bytes = families.iter().map(|f| f.1).max().unwrap();
        let mut regions = Vec::new();
        let mut b = Bump(0);
        let mut take = |name: &'static str, n: u64| {
            let a = b.take(n);
            regions.push((name, n.next_multiple_of(256)));
            a
        };
        // The down GEMM consumes xn before the up GEMM writes g. The mid shader finishes
        // reading the down partials before the post shader writes the mixed activations.
        let xn_tiles = gemm::x_bytes(tk, 8192);
        // Family projection weights are live between mixers. In the mixer, the same
        // space holds the activation tiles and the two mixer weight matrices instead.
        let wd_bytes = ws * gemm::w_bytes(260, 8192);
        let wu_bytes = ws * gemm::w_bytes(8192, 256);
        let xn = take(
            "decoded weights | mixer input tiles",
            (2 * xn_tiles + wd_bytes + wu_bytes).max(ws * W_BYTES),
        );
        let wd = xn + 2 * xn_tiles;
        let mixed_tiles = gemm::x_bytes(tk, 2048);
        let mixed_f32 = t * 2048 * 4;
        let out_offset = mixed_f32 + 2 * mixed_tiles;
        let partials = take(
            "mixer down partials | mixed",
            (DOWN_SEGS as u64 * t * LI as u64 * 4).max(out_offset + mixed_f32),
        );
        // Batched experts overwrite the family region, up to the residual.
        // A single chunk keeps the residual before the family so the mixer
        // area can be used for cold blocks without touching attention inputs.
        let batch_family = (u > tk).then(|| {
            let fam = take("family region", fam_bytes);
            let used = fam + fam_bytes.next_multiple_of(256);
            take(
                "expert batch",
                batch::expert_bytes(u, xtx::eligible(name, tk, u)).saturating_sub(used),
            );
            fam
        });
        let res = take("residual", u as u64 * 8192 * 4);
        let scale = take("small", t * 16);
        let lo16 = take("small", gemm::x_bytes(tk, 256));
        let inj = [take("small", t * 16), take("small", t * 16)];
        let fam = batch_family.unwrap_or_else(|| take("family region", fam_bytes));
        let xn32 = take("exact-mode inputs", EXACT_MAX as u64 * 8192 * 4);
        let lo32 = take("exact-mode inputs", EXACT_MAX as u64 * 256 * 4);
        let lo16_lo = take("small", gemm::x_bytes(tk, 256));
        let hc = take("small", 8192 * 4);
        let dsum = take("small", t * 16 * 32);
        let wide = if u > t as u32 {
            batch::Wide::at(batch::Wide::bytes(u).map(|n| take("expert batch", n)))
        } else {
            batch::Wide::default()
        };
        let a = Addrs {
            res,
            xn16: xn,
            scale,
            li: partials,
            lo16,
            g: xn,
            mixed: partials,
            mixed16: partials + mixed_f32,
            inj,
            out: partials + out_offset,
            wd,
            wu: wd + wd_bytes,
            wbig: xn,
            fam,
            fam_bytes,
            xn32,
            lo32,
            xn16_lo: xn + xn_tiles,
            lo16_lo,
            mixed16_lo: partials + mixed_f32 + mixed_tiles,
            hc,
            dsum,
            stage: Stage::in_family(fam, fam_bytes, attention, ctx, tiered),
            step: 0,
            rounds: 0,
            ple: 0,
            wide,
        };
        // merge repeated names, first-seen order
        let mut merged: Vec<(&'static str, u64)> = Vec::new();
        for (n, v) in regions {
            match merged.iter_mut().find(|e| e.0 == n) {
                Some(e) => e.1 += v,
                None => merged.push((n, v)),
            }
        }
        debug_assert_eq!(merged.iter().map(|r| r.1).sum::<u64>(), b.0);
        (
            a,
            PrefillPlan {
                tokens: tk,
                regions: merged,
                families,
            },
        )
    }

    /// `hot`: the ring of a tiered K/V cache ([`AttnCache::spec_hot`]), 0 otherwise.
    pub(in crate::decode) fn new(
        gpu: &Gpu,
        ctx: u32,
        hot: u32,
        arena: Option<&crate::moe_cache::MoeCache>,
    ) -> Result<Prefill> {
        if pf_batch() > pf_max() && pf_batch() > chunk::ring_batch(if hot == 0 { ctx } else { hot })
        {
            return Err(gpu::Error::Shader(
                "expert batch exceeds safe KV ring limit".into(),
            ));
        }
        let (mut a, plan) = Self::plan_on(Some(&gpu.name), ctx, hot, pf_max(), pf_batch());
        let bytes = plan.bytes();
        let split = split();
        #[cfg(feature = "kernel-tuning")]
        let use_prep = format::check_experiments(pf_max() as u64, split, hot, a.fam_bytes)?;
        let pstep_bytes = rounds_offset(pf_batch()) + 16 * u64::from(pf_batch() / ATT_ROUND);
        let ple_bytes = u64::from(pf_batch()) * 2048 * 4;
        // XT28 experiment (`MOE_UNIFY_ARENA=1`): alias the scratch out of the MoeCache pool at a
        // fixed offset past the single ring slot, so decode-time slots can span the whole pool.
        let mut arena_alias = false;
        let buf = match arena
            .filter(|_| crate::moe_cache::unify_arena() && crate::moe_cache::unify_alias())
        {
            Some(mc) => {
                let (layer_bytes, _) = mc.prefill_ring_info();
                if mc.pool_size() >= layer_bytes + bytes {
                    arena_alias = true;
                    mc.pool_buf().alias(layer_bytes, bytes)
                } else {
                    eprintln!(
                        "MOE_UNIFY_ARENA: pool too small for aliased scratch; falling back to a fresh buffer"
                    );
                    gpu.buffer(Heap::Device, bytes)?
                }
            }
            None => gpu.buffer(Heap::Device, bytes)?,
        };
        if crate::moe_cache::unify_arena() {
            eprintln!(
                "MOE_UNIFY_ARENA: scratch {:.1} MiB @ 0x{:x} (aliased={})",
                bytes as f64 / (1024.0 * 1024.0),
                buf.addr,
                arena_alias
            );
        }
        // XT28 follow-up: the aliased scratch can sit on recycled VRAM, and a few sub-buffers are
        // read before being fully written. Zero it once at creation (MOE_ZFILL=0 disables).
        if arena_alias && std::env::var("MOE_ZFILL").ok().as_deref() != Some("0") {
            gpu.once(|r| r.fill(&buf, 0, bytes, 0))?;
        }
        let pstep = crate::pending::buffer(gpu, Heap::Bar, pstep_bytes)?;
        let ple_emb = crate::pending::buffer(gpu, Heap::Bar, ple_bytes)?;
        let o = buf.addr;
        for x in &mut a.inj {
            *x += o;
        }
        for x in [
            &mut a.res,
            &mut a.scale,
            &mut a.lo16,
            &mut a.fam,
            &mut a.xn32,
            &mut a.lo32,
            &mut a.lo16_lo,
            &mut a.hc,
            &mut a.dsum,
            &mut a.xn16,
            &mut a.li,
            &mut a.g,
            &mut a.mixed,
            &mut a.mixed16,
            &mut a.out,
            &mut a.wd,
            &mut a.wu,
            &mut a.wbig,
            &mut a.xn16_lo,
            &mut a.mixed16_lo,
        ] {
            *x += o;
        }
        a.stage = a.stage.map(|st| st.at(o));
        a.wide = a.wide.moved(o);
        (a.step, a.rounds, a.ple) = (
            pstep.addr,
            pstep.addr + rounds_offset(pf_batch()),
            ple_emb.addr,
        );
        let k = |n: &'static str, s: &[u8]| gpu.kernel(n, s, 32, &[]);
        let gemm = Gemm::new(gpu, dense_split())?;
        a.stage = Stage::configured(&a, ctx, hot, &gemm);
        #[cfg(feature = "kv-sweep")]
        if (ctx == 524288 || std::env::var("PF_KV_SWEEP").as_deref() == Ok("bounded"))
            && let Some(s) = a.stage
        {
            eprintln!(
                "sweep plan hot={hot} stage_slots={} mixer={}",
                s.slots,
                s.map < a.fam
            );
        }
        gemm.correction
            .set(gemm::Correction::from_env("PF_DENSE_CORRECTION"));
        // the product kernel's block shape, grid order and loads ahead (TODO F15); unset = the form before
        gemm.form.set(gemm::Form::from_env());
        let expert = gemm::Correction::from_env("PF_EXPERT_CORRECTION").specialization(split);
        // k-steps whose pair tiles are in flight in the single-f16 expert GEMMs (`inc/gemm_exp.glsl`, TODO F25:
        // bit-identical, +8 % cold prefill at 2,048-token chunks); `PF_EXP_AHEAD=0` = a tile loaded at its product
        let exp_ahead: u32 = std::env::var("PF_EXP_AHEAD").map_or(1, |v| match v.as_str() {
            "0" => 0,
            "1" => 1,
            "2" => 2,
            "4" => 4,
            _ => panic!("PF_EXP_AHEAD = {v}"),
        });
        // with it: the next weight block's words loaded before the products (`PF_EXP_WAHEAD=1`, TODO F25)
        let exp_wahead =
            (exp_ahead != 0 && std::env::var("PF_EXP_WAHEAD").is_ok_and(|v| v == "1")) as u32;
        // the mixer's up product and last part in one kernel (TODO F14: bit-identical, +2 … +3 % cold prefill
        // at 2,048-token chunks); `PF_HC_FUSE=0` = the two kernels, `WG.TN.TI.XI` = another shape
        let fast = xtx::enabled(gpu);
        let upmix = match std::env::var("PF_HC_FUSE")
            .as_deref()
            .unwrap_or("256.1.1.1")
        {
            _ if fast => Some(xtx::upmix(gpu)?),
            "0" => None,
            _ if gemm.split || std::env::var("PF_EXACT").is_ok_and(|v| v == "1") => None,
            v => {
                let f: Vec<u32> = v
                    .split('.')
                    .map(|x| x.parse().unwrap_or(u32::MAX))
                    .collect();
                let (wg, tn) = (f[0], f.get(1).copied().unwrap_or(u32::MAX));
                let (ti, xi) = (
                    f.get(2).copied().unwrap_or(1),
                    f.get(3).copied().unwrap_or(0),
                );
                // 16 accumulators and 32 KB of shared memory at most; 4 element tiles spill
                let ok = wg.is_multiple_of(32)
                    && wg <= 256
                    && [1, 2, 4].contains(&tn)
                    && [1, 2].contains(&ti)
                    && xi <= 1
                    && ti * tn <= 4
                    && wg / 32 * ti * tn <= 8;
                assert!(
                    ok && f.len() <= 4,
                    "PF_HC_FUSE = {v}, expected WG.TN[.TI.XI] (128.1.2.1, 64.2 …)"
                );
                // timing experiments only (wrong results): `PF_HC_FUSE_ABL`, see the kernel
                let abl = std::env::var("PF_HC_FUSE_ABL")
                    .map_or(0, |v| v.parse().expect("PF_HC_FUSE_ABL"));
                let kern = gpu.kernel(
                    "pf_hc_upmix",
                    kernels::PF_HC_UPMIX,
                    32,
                    &[wg, tn, abl, ti, xi],
                )?;
                Some((kern, [wg / 32, tn, ti, xi]))
            }
        };
        // gate + up + SwiGLU of the routed experts in one kernel (TODO F13: +6 % cold prefill at 2,048-token
        // chunks; h one f16 step off in 6e-5 of its values), single f16; `PF_EXP_GU=0` = the three kernels
        let exp_gu = (!std::env::var("PF_EXP_GU").is_ok_and(|v| v == "0")
            && !split
            && !std::env::var("PF_EXACT").is_ok_and(|v| v == "1"))
        .then(|| grids::gate_up(gpu))
        .transpose()?;
        if fast {
            eprintln!("engine: XTX prefill enabled (2048/8192, F16)");
        }
        Ok(Prefill {
            batch: (pf_batch() > pf_max())
                .then(|| batch::Kernels::new(gpu))
                .transpose()?,
            ring_end: None,
            #[cfg(feature = "kernel-tuning")]
            delta_prep: use_prep.then(|| gdn::prep_kernels(gpu)).transpose()?,
            gemm,
            upmix,
            exp_gu,
            pre: k("pf_hc_pre", kernels::PF_HC_PRE)?,
            mid: k("pf_hc_mid", kernels::PF_HC_MID)?,
            post: k("pf_hc_post", kernels::PF_HC_POST)?,
            comb: k("pf_combine", kernels::PF_COMBINE)?,
            conv: k("pf_gdn_conv", kernels::PF_GDN_CONV)?,
            xtx: fast.then(|| xtx::Fused::new(gpu)).transpose()?,
            delta: if fast {
                xtx::delta(gpu)?
            } else {
                grids::delta(gpu)?
            },
            gdn_prep: k("pf_gdn_prep", kernels::PF_GDN_PREP)?,
            gdn_scan: k("pf_gdn_scan", kernels::PF_GDN_SCAN)?,
            ple_mix: k("pf_ple_mix", kernels::PF_PLE_MIX)?,
            ple_conv: k("pf_ple_conv", kernels::PF_PLE_CONV)?,
            mtp_in_batch: mtp_batch()
                .then(|| k("pf_mtp_in", kernels::PF_MTP_IN))
                .transpose()?,
            sort: grids::sort(gpu)?,
            gather: k("pf_moe_gather", kernels::PF_MOE_GATHER)?,
            attn_q8: gpu.kernel("pf_attn_q8", kernels::PF_ATTN_Q8, 32, &[0, 0])?,
            attn_q8_ring: (hot != 0)
                .then(|| gpu.kernel("pf_attn_q8", kernels::PF_ATTN_Q8, 32, &[0, hot]))
                .transpose()?,
            pair: pair::Pair::new(gpu, ctx, hot, a.xn32)?,
            stage_k: (hot != 0)
                .then(|| gpu.kernel("pf_stage", kernels::PF_STAGE, 32, &[hot]))
                .transpose()?,
            attn_f32: !std::env::var("PF_ATTN_WMMA").is_ok_and(|v| v == "1")
                || std::env::var("PF_EXACT").is_ok_and(|v| v == "1"),
            score_mm: match std::env::var("PF_ATTN_SCORE").as_deref() {
                _ if std::env::var("PF_EXACT").is_ok_and(|v| v == "1") => None,
                Ok("0") => None,
                Ok("f16") => Some(false),
                Err(_) | Ok("1") | Ok("split") => Some(true),
                Ok(v) => panic!("PF_ATTN_SCORE = {v}"),
            },
            exp: vec![
                (
                    GgmlType::IQ4_XS,
                    gpu.kernel(
                        "gemm_exp_iq4_xs",
                        kernels::GEMM_EXP_IQ4_XS,
                        32,
                        &[expert, exp_ahead, exp_wahead],
                    )?,
                ),
                (
                    GgmlType::Q4_K,
                    gpu.kernel(
                        "gemm_exp_q4_k",
                        kernels::GEMM_EXP_Q4_K,
                        32,
                        &[expert, exp_ahead, exp_wahead],
                    )?,
                ),
                (
                    GgmlType::Q5_K,
                    gpu.kernel(
                        "gemm_exp_q5_k",
                        kernels::GEMM_EXP_Q5_K,
                        32,
                        &[expert, exp_ahead, exp_wahead],
                    )?,
                ),
            ],
            exp1: if split && (mixer::single_role("exp_gu") || mixer::single_role("exp_down")) {
                vec![
                    (
                        GgmlType::IQ4_XS,
                        gpu.kernel("gemm_exp_iq4_xs", kernels::GEMM_EXP_IQ4_XS, 32, &[0])?,
                    ),
                    (
                        GgmlType::Q4_K,
                        gpu.kernel("gemm_exp_q4_k", kernels::GEMM_EXP_Q4_K, 32, &[0])?,
                    ),
                ]
            } else {
                Vec::new()
            },
            exp_int: (split && !std::env::var("PF_INT2").is_ok_and(|v| v == "0"))
                .then(|| {
                    Ok(ExpInt {
                        q4_k: k("gemm_expi_q4_k", kernels::GEMM_EXPI_Q4_K)?,
                        subsum: k("pf_subsum", kernels::PF_SUBSUM)?,
                        iq4_xs: k("gemm_exps_iq4_xs", kernels::GEMM_EXPS_IQ4_XS)?,
                        dq5: k("dqi_q5_k", kernels::DQI_Q5_K)?,
                        mul5: {
                            let m = |(tm, tn): (u32, u32)| {
                                gpu.kernel("gemm_f16i", kernels::GEMM_F16I, 32, &[256, tm, tn])
                            };
                            [m(DENSE_TILES[0])?, m(DENSE_TILES[1])?, m(DENSE_TILES[2])?]
                        },
                    })
                })
                .transpose()?,
            dense2: dense_split()
                && !std::env::var("PF_INT2_OFF").is_ok_and(|v| v.split(',').any(|x| x == "dense")),
            moe_mv: std::env::var("PF_MOE_MV").is_ok_and(|v| v == "1")
                || std::env::var("PF_EXACT").is_ok_and(|v| v == "1"),
            buf,
            arena_alias,
            exp_split: split,
            exact: std::env::var("PF_EXACT").is_ok_and(|v| v == "1"),
            pstep: pstep.commit(),
            ple_emb: ple_emb.commit(),
            a,
            img: None,
            img_on: false,
            stage_on: !std::env::var("PF_STAGE").is_ok_and(|v| v == "0"),
            stage_samples: stage_stats::enabled().then_some(0),
        })
    }

}
