//! Allocation of the per-sequence memory and the kernels.

use super::*;
mod pending;
use crate::pending::Pending;

fn check_layout(ctx: u32, hot: u32, q8: bool, seqs: usize) -> Result<()> {
    if !crate::attn::valid_layout(ctx, hot, q8, seqs) {
        return Err(gpu::Error::Missing(format!(
            "unsupported decoder layout (ctx={ctx}, hot={hot}, q8={q8}, seqs={seqs})"
        )));
    }
    Ok(())
}

impl<'g> Decoder<'g> {
    /// [`Decoder::with_vision`] with `seqs` resident sequences (TODO MA2, `decode/seat.rs`): each has
    /// `ctx` cells with `hot` of them on the card ([`crate::attn::seq_room`] shares out what one
    /// sequence has), and the decoder works on one at a time ([`Decoder::seq_switch`]). 1 = the
    /// decoder as it always was.
    #[allow(clippy::too_many_arguments)]
    pub fn with_seqs(
        gpu: &'g Gpu,
        w: &DeviceWeights,
        ctx: u32,
        eps: f32,
        rope_base: f32,
        timed: bool,
        kv_q8: bool,
        hot: u32,
        vision: bool,
        seqs: usize,
    ) -> Result<Decoder<'g>> {
        check_layout(ctx, hot, kv_q8, seqs)?;
        let free = |b| gpu.free(b);
        let arena = |size| {
            gpu.arena(Heap::Device, size)
                .map(|a| Pending::new(a, |a| free(a.buffer)))
        };
        let mut attn = Pending::new(AttnKernels::new(gpu)?, |a| a.destroy(gpu));
        (attn.win_score, attn.win_deep) = crate::attn::score_win(ctx);
        let mpos = if vision {
            let mut b = Pending::new(gpu.buffer(Heap::Bar, u64::from(ctx) * 16)?, free);
            // SAFETY: nothing runs yet
            for (cell, w) in unsafe { b.bytes_mut() }.chunks_exact_mut(16).enumerate() {
                for a in 0..3 {
                    w[4 * a..4 * a + 4].copy_from_slice(&(cell as u32).to_le_bytes());
                }
            }
            attn.set_mrope(gpu, b.addr)?;
            Some(b)
        } else {
            None
        };
        let kv_slots = crate::attn::seq_slots(ctx, hot, seqs);
        if hot < ctx {
            attn.set_hot(gpu, hot, kv_slots)?;
            gpu.check_budget(
                Heap::Host,
                resident_host_bytes(ctx, hot, kv_q8, seqs),
                HOST_KEEP,
            )?;
        }
        let k = Kernels {
            mv: MatVec::new(gpu)?,
            hc: Hc::new(gpu)?,
            hcf: HcFused::new(gpu)?,
            gdn: GdnKernels::new(gpu)?,
            moe: MoeKernels::new(gpu)?,
            attn: attn.commit(),
            smp: Sampler::new(gpu)?,
            ple: PleKernels::new(gpu)?,
            mtp_in: gpu.kernel("mtp_in", kernels::MTP_IN, 32, &[])?,
            gather: gpu.kernel("gather_rows", kernels::GATHER_ROWS, 32, &[])?,
        };
        let k = Pending::new(k, |k| k.destroy(gpu));
        let step = Pending::new(gpu.buffer(Heap::Bar, STEP_BYTES)?, free);

        let ab = AttnScratch::bytes(ctx);
        let total = step_scratch(ab);
        let mut scratch = arena(total)?;
        let mut a = |n: u64| scratch.alloc(n).map(|s| s.addr);
        let (s, ple_win) = Scratch::layout(ab, true, &mut a)?;

        let n_gdn = (0..N_LAYER).filter(|&i| !is_attn(i)).count() as u64;
        let mut states = arena(n_gdn * GdnState::BYTES.next_multiple_of(256))?;
        // XT34/pool-sizing: layers whose expert weights live on HOST change the KV slot geometry.
        let has_host_moe = (0..N_LAYER).any(|il| {
            w.get(&format!("blk.{il}.ffn_gate_exps.weight"))
                .is_some_and(|t| t.heap == Heap::Host)
        });
        let buffers = || {
            Pending::new(Vec::new(), |v: Vec<Buffer>| {
                v.into_iter().rev().for_each(free)
            })
        };
        let sweep = prefill::sweep::Pool::allocate(gpu, ctx, hot, kv_q8, seqs, vision)?
            .map(|s| Pending::new(s, |s| gpu.free(s.buf)));
        let mut caches = buffers();
        let mut hosts = buffers();
        let mut slotbufs = buffers();
        // one cache: its block on the card and, tiered, its host block
        let mut cache = |caches: &mut Vec<Buffer>| -> Result<AttnCache> {
            let size = AttnCache::bytes_hot(ctx, kv_q8, hot);
            let b = match &sweep {
                Some(pool) if caches.len() < N_LAYER / 4 => {
                    // SAFETY: the decoder (or rollback guard) keeps the owner
                    // alive through the last use of every cache view.
                    unsafe { pool.buf.device_view(caches.len() as u64 * size, size) }
                }
                _ => gpu.buffer(Heap::Device, size)?,
            };
            let mut c = AttnCache {
                ctx,
                base: b.addr,
                q8: kv_q8,
                hot,
                host: 0,
                slots: kv_slots,
                slot: 0,
                slot_planes: 0,
            };
            caches.push(b);
            if hot < ctx {
                let h = gpu.buffer(Heap::Host, AttnCache::host_bytes(ctx, kv_q8))?;
                c.host = h.addr;
                hosts.push(h);
            }
            if kv_slots != 0 {
                let sz = if has_host_moe {
                    AttnCache::slot_head_bytes(ctx, kv_slots)
                } else {
                    AttnCache::slot_bytes(ctx, kv_q8, kv_slots)
                };
                let sb = gpu.buffer(Heap::Device, sz)?;
                c.slot = sb.addr;
                slotbufs.push(sb);
            }
            Ok(c)
        };
        let mut layers = Vec::with_capacity(N_LAYER);
        for il in 0..N_LAYER {
            let mixer = if is_attn(il) {
                Mixer::Attn(AttnW::from_weights(w, il), cache(&mut caches)?)
            } else {
                Mixer::Gdn(
                    GdnW::from_weights(w, il),
                    states.alloc(GdnState::BYTES)?.addr,
                )
            };
            layers.push(Layer {
                hc_attn: MixerW::from_weights(w, &format!("blk.{il}.hc_attn")),
                hc_ffn: MixerW::from_weights(w, &format!("blk.{il}.hc_ffn")),
                mixer,
                moe: MoeW::from_weights(w, &format!("blk.{il}")),
            });
        }
        let ple = PleW::from_weights(w);
        let mcache = cache(&mut caches)?;
        let weights = w.get("blk.40.nextn.eh_proj.weight").map(|eh| {
            assert_eq!(eh.dims, vec![4096, 2048]);
            let f32v = |n: &str, len: u64| {
                let x = w.get(n).unwrap_or_else(|| panic!("{n}"));
                assert_eq!((x.ty, x.dims.clone()), (GgmlType::F32, vec![len]), "{n}");
                x.addr
            };
            MtpWeights {
                eh_ty: eh.ty,
                eh: eh.addr,
                enorm: f32v("blk.40.nextn.enorm.weight", 2048),
                hnorm: f32v("blk.40.nextn.hnorm.weight", 8192),
                hc_attn: MixerW::from_weights(w, "blk.40.hc_attn"),
                hc_ffn: MixerW::from_weights(w, "blk.40.hc_ffn"),
                attn: AttnW::from_weights(w, 40),
                moe: MoeW::from_weights(w, "blk.40"),
                head: MixerW::from_weights(w, "blk.40.nextn.hc_head"),
            }
        });
        // `mut`: the kv-plane assignment below bases each layer's (and mtp's) slot planes.
        let mut mtp = Mtp {
            weights,
            cache: mcache,
        };
        // verify-window memory: every per-token buffer × MAX_COLS plus the per-layer commit stores;
        // `wscratch_bytes` mirrors this exact total for cardfit's slot prediction.
        let total = scratch::wscratch_bytes(ctx);
        let mut wscratch = arena(total)?;
        let ws = Scratch::alloc(ctx, MAX_COLS as u64, &mut |n| {
            wscratch.alloc(n).map(|s| s.addr)
        })?;
        let mut gdn_stores = Vec::with_capacity(N_LAYER);
        for il in 0..N_LAYER {
            gdn_stores.push(if is_attn(il) {
                None
            } else {
                Some(GdnStore {
                    raw: wscratch.alloc(GdnStore::BYTES[0])?.addr,
                    qkv: wscratch.alloc(GdnStore::BYTES[1])?.addr,
                    ba: wscratch.alloc(GdnStore::BYTES[2])?.addr,
                })
            });
        }
        let ple_store = wscratch.alloc(STORE_BYTES)?.addr;
        // Leave enough VRAM for prefill_alloc + shortlist (+ DEVICE_KEEP) when sizing the MoE LRU cache.
        let pf_head = if crate::moe_cache::unify_arena() && crate::moe_cache::unify_alias() {
            // XT28 experiment: the pool reclaims the prefill reservation (scratch is aliased out of
            // the pool); keep only a margin for the draft shortlist + tower headroom.
            128 << 20
        } else {
            // XT34: exact reserve = the prefill scratch plan + the shortlist. The old constants
            // (520/460 MiB) stranded ~22 MiB ≈ 13 expert slots in the pool sizing; measured actuals
            // at serving geometry are scratch 419.4 + PLE/pstep ~16 + shortlist 78.8 = ~514 MiB. The shortlist term
            // is a configured constant (default `--shortlist` 40960 / cap 8192 → 78.8 MiB measured,
            // rounded up to 80): both terms are allocated after the pool at load under the same
            // check, so a config that raises the shortlist must re-audit this constant.
            // + PLE rows (pf_max * 2048 * 4 B on BAR) + pstep (rounded up): these BAR
            // allocations also draw on the device budget and were missing from the first
            // XT34 pass, leaving the post-pool shortlist allocation ~14 MiB short.
            // + 8 MiB tower margin: the vision tower's device allocation lands after the
            // shortlist under the same budget check and failed by ~2 MiB at zero margin.
            Self::prefill_plan(ctx, prefill::pf_max()).bytes()
                + u64::from(prefill::pf_max()) * 2048 * 4
                + (1 << 20)
                + (88 << 20)
        };
        let kv_planes_per = if has_host_moe && kv_slots != 0 {
            AttnCache::slot_planes_bytes(kv_q8, kv_slots).next_multiple_of(256)
        } else {
            0
        };
        let kv_planes_total = 11 * kv_planes_per;
        // XT29: with the scratch-pool experiment on, the planes move to the prefill scratch tail and
        // the pool keeps its full slot count (`kv_planes_bytes = 0`). Feasibility: extension window
        // [0, res_off), residual region, and the planes at the tail must not overlap.
        let scratch_pool = crate::moe_cache::scratch_pool()
            && {
                let plan = Self::prefill_plan(ctx, prefill::pf_max());
                let mut res_off = 0u64;
                let mut res_sz = 0u64;
                for (name, sz) in &plan.regions {
                    if name.contains("residual") {
                        res_sz = *sz;
                        break;
                    }
                    res_off += sz;
                }
                let ok = res_off + res_sz + kv_planes_total <= plan.bytes();
                if !ok {
                    eprintln!(
                        "MOE_SCRATCH_POOL: layout infeasible (res_off={res_off} res_sz={res_sz} planes={kv_planes_total} total={})",
                        plan.bytes()
                    );
                }
                ok
            };
        // XT52 (`CKPT_ASYNC=1`): device staging for async checkpoint drains, allocated BEFORE the pool
        // so the pool honestly shrinks by its size (~66 MiB at serving geometry). Size = the
        // ckpt_parts() total: GDN states + PLE conv window + final residual + one ring part per cache.
        let mut ckpt_staging: Option<Buffer> = None;
        let mut ckpt_sem: Option<gpu::vk::Semaphore> = None;
        if std::env::var("CKPT_ASYNC").is_ok_and(|v| v == "1") {
            let n: u64 =
                states.buffer.size + WIN_BYTES + 8192 * 4 + caches.len() as u64 * (8 * 128 * 2);
            match gpu
                .buffer(Heap::Device, n)
                .and_then(|b| gpu.timeline_semaphore(0).map(|s| (b, s)))
            {
                Ok((b, s)) => {
                    eprintln!(
                        "CKPT_ASYNC: device staging {:.1} MiB @ {:#x} allocated before pool sizing",
                        n as f64 / (1 << 20) as f64,
                        b.addr
                    );
                    ckpt_staging = Some(b);
                    ckpt_sem = Some(s);
                }
                Err(e) => eprintln!("CKPT_ASYNC: staging alloc failed ({e}); sync drains"),
            }
        }
        // Drift visibility (P2.0b): the actual leftover at pool sizing — compare against the
        // cardfit prediction logged at startup.
        eprintln!(
            "pool sizing: free={} MiB pf_head={} keep={}",
            gpu.budget(Heap::Device)?.free() >> 20,
            pf_head >> 20,
            gpu::device_keep() >> 20
        );
        let moe_cache = crate::moe_cache::MoeCache::new(
            gpu,
            w,
            &mut layers,
            pf_head,
            if scratch_pool { 0 } else { kv_planes_total },
        )?;
        if kv_planes_total > 0 {
            if scratch_pool && moe_cache.is_some() {
                // XT29: plane bases are assigned when the scratch is attached (prefill/run.rs).
            } else if let Some(ref mc) = moe_cache {
                let base = mc.kv_planes_base();
                let mut idx = 0u64;
                for l in &mut layers {
                    if let Mixer::Attn(_, ref mut c) = l.mixer {
                        c.slot_planes = base + idx * kv_planes_per;
                        idx += 1;
                    }
                }
                mtp.cache.slot_planes = base + idx * kv_planes_per;
            } else {
                // MoeCache was skipped (too few slots); fall back to dedicated full slotbufs.
                for b in slotbufs.drain(..) {
                    gpu.free(b);
                }
                let full_sz = AttnCache::slot_bytes(ctx, kv_q8, kv_slots);
                for l in &mut layers {
                    if let Mixer::Attn(_, ref mut c) = l.mixer {
                        let sb = gpu.buffer(Heap::Device, full_sz)?;
                        c.slot = sb.addr;
                        slotbufs.push(sb);
                    }
                }
                let sb = gpu.buffer(Heap::Device, full_sz)?;
                mtp.cache.slot = sb.addr;
                slotbufs.push(sb);
            }
        }
        let d = Decoder {
            mpos: mpos.map(Pending::commit),
            mpos_tail: (0, 0),
            gpu,
            k: k.commit(),
            layers,
            head: HeadW::from_weights(w),
            ple,
            s,
            ple_win,
            eps,
            rope_base,
            ctx,
            kv_q8,
            kv_hot: hot,
            host_cache: HostCacheMemory::new(
                hosts.iter().map(|b| b.size).sum::<u64>() * seqs as u64,
            ),
            hosts: hosts.commit(),
            host_spare: Vec::new(),
            page_store: Vec::new(),
            page_index: Default::default(),
            seated_pages: Vec::new(),
            store_tick: 0,
            page_stats: Default::default(),
            park_keep: HOST_KEEP,
            force_copy_park: false,
            tier: Default::default(),
            kv_slots,
            slotbufs: slotbufs.commit(),
            // the maps are emptied by the first submission
            slot_top: [u32::MAX; 2],
            // XT29: only when the gate is on AND the layout is feasible — an infeasible run keeps
            // its planes in the pool tail, and attach must not move them into the scratch.
            scratch_planes_per: if scratch_pool { kv_planes_per } else { 0 },
            scratch_planes_total: if scratch_pool { kv_planes_total } else { 0 },
            step: step.commit(),
            scratch: scratch.commit(),
            states: states.commit(),
            caches: caches.commit(),
            sweep: sweep.map(Pending::commit),
            cmd: None,
            timed,
            span: false,
            skip: std::env::var("DECODE_SKIP").unwrap_or_default(),
            snap: None,
            #[cfg(feature = "qsa-trace")]
            qsa: None,
            sections: Vec::new(),
            res_final: 0,
            mtp,
            mtp_full_cell: std::env::var("MTP_FULL_CELL").is_ok_and(|v| v == "1"),
            cmd_mtp: None,
            ws,
            wscratch: wscratch.commit(),
            wide: None,
            gdn_stores,
            ple_store,
            cmd_win: [None, None, None, None],
            cmd_winq: [None, None, None, None],
            commit: 0,
            awaiting: 0,
            host: HostTimes::default(),
            elog: None,
            win_last: (0, 0),
            cmd_flush: None,
            h_src: HSrc::Zero,
            win_pos: 0,
            step_tick: 0,
            mtp_pos: 0,
            cmd_draft: HashMap::new(),
            cmd_quiet: None,
            short: None,
            slots: Vec::new(),
            slot_free: Vec::new(),
            ckpt_staging,
            ckpt_sem,
            ckpt_drain_val: 0,
            ckpt_cmds: None,
            pf: None,
            replica: None,
            pf_last: (0, 0),
            moe_cache,
            cmd_split: None,
            cmd_quiet_split: None,
            cmd_win_split: [None, None, None, None],
            cmd_winq_split: [None, None, None, None],
            phases_on: false,
            ph_tier: Vec::new(),
            ph_ensure: Vec::new(),
            ph_run: Vec::new(),
            ahead: Vec::new(),
            trace: Default::default(),
            pf_sel: None,
            split: None,
            seats: Vec::new(),
            homes: Vec::new(),
            seat: 0,
            pair: None,
            pair_idle: Vec::new(),
            step_first: None,
        };
        pending::initialize(d, seqs)
    }
}

fn step_scratch(ab: impl IntoIterator<Item = u64>) -> u64 {
    let mut sizes: Vec<u64> = Vec::new();
    sizes.extend(HcFusedScratch::BYTES);
    sizes.extend(GdnScratch::BYTES);
    sizes.extend(ab);
    sizes.extend(MoeScratch::BYTES);
    sizes.extend([
        8192 * 4,
        8192 * 4,
        2048 * 4,
        16,
        16,
        2048 * 4,
        8192 * 4,
        2048 * 4,
        N_VOCAB as u64 * 4,
        cand_bytes(N_VOCAB),
        WIN_BYTES,
        8192 * 4,
        8192 * 4,
        4 * 4096 * 4,
    ]);
    sizes.extend(HcScratch::BYTES);
    sizes.iter().map(|s| s.next_multiple_of(256)).sum()
}

/// Requested bytes for the shared decoder and its resident seats prior to
/// prefill, shortlist and host checkpoint allocations (text worker).
pub fn text_buffers(ctx: u32, hot: u32, q8: bool, seqs: usize) -> Result<u64> {
    check_layout(ctx, hot, q8, seqs)?;
    let seats = seqs as u64;
    let n = (0..N_LAYER).filter(|&i| !is_attn(i)).count() as u64;
    let slots = crate::attn::seq_slots(ctx, hot, seqs);
    let mut cache = AttnCache::bytes_hot(ctx, q8, hot);
    if slots > 0 {
        cache += AttnCache::slot_bytes(ctx, q8, slots);
    }
    let stores: u64 = GdnStore::BYTES
        .iter()
        .map(|b| b.next_multiple_of(256))
        .sum();
    let mut seat = n * (GdnState::BYTES.next_multiple_of(256) + stores)
        + STORE_BYTES
        + (N_LAYER as u64 - n + 1) * cache;
    if seqs > 1 {
        seat += seat::HOME
            .iter()
            .map(|b| b.next_multiple_of(256))
            .sum::<u64>();
    }
    let mut total = STEP_BYTES + step_scratch(AttnScratch::bytes(ctx)) + seats * seat;
    Scratch::alloc(ctx, MAX_COLS as u64, &mut |size| {
        total += size.next_multiple_of(256);
        Ok(0)
    })?;
    Ok(total + resident_host_bytes(ctx, hot, q8, seqs))
}
