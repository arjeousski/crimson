//! Try smaller working sets without changing the user-visible context.
use super::*;

pub(super) fn select(
    w: &model::Weights,
    opt: &Options,
    special: &[u32],
    name: &str,
    s: &Snapshot,
) -> (Result<Admission, String>, Value) {
    let chunk = if gpu::window_prefill() {
        0
    } else {
        Decoder::preferred_chunk(name)
    };
    let mut report = json!({"snapshot":describe(name,s),"automatic":opt.placement.auto,
        "ctx":opt.ctx,"hot":opt.hot,"kv":if opt.kv_q8 {"q8"} else {"f16"},"seqs":opt.seqs,
        "spec":opt.depth.drafts(),"mtp_weights":opt.depth.drafts()>0,"expert_cache_bytes":0,"chunk":chunk});
    let result = (|| {
        let r = runtime(w, opt, special, chunk)?;
        let order = opt
            .placement
            .order
            .clone()
            .unwrap_or_else(engine::weights::tuned_spill_order);
        let count = if opt.placement.auto {
            engine::budget::auto_count(name, s.cap, opt.placement.committed.get().copied())
        } else {
            Some(opt.host_expert_layers)
        };
        let automatic = opt.placement.long && !opt.placement.fixed_hot;
        let mut last = String::new();
        let mut best: Option<(Runtime, u32, Admission)> = None;
        let allow_small = chunk == 2048 && Decoder::prefill_chunk().is_none();
        let candidates = layouts(r, automatic, allow_small).flat_map(|layout| {
            Decoder::batch_candidates(name, layout.chunk, layout.hot)
                .into_iter()
                .map(move |batch| (layout, batch))
        });
        for (layout, batch) in candidates {
            let mut cost = layout.cost_on(Some(name), batch)?;
            cost.keep = opt.placement.keep;
            let result =
                cost.choose_reported(&w.model, s, count, &order, opt.depth.drafts() > 0, |a| {
                    describe_layout(&mut report, layout, r.hot, batch);
                    describe_cost(&mut report, a, s, r.park, r.cache_limit);
                });
            match result {
                Ok(a)
                    if best
                        .as_ref()
                        .is_none_or(|(_, _, p)| a.layers.len() < p.layers.len()) =>
                {
                    let done = count.is_some() || a.layers.is_empty();
                    best = Some((layout, batch, a));
                    if done {
                        break;
                    }
                }
                Ok(_) => {}
                Err(e) => last = e,
            }
        }
        let Some((layout, batch, a)) = best else {
            return Err(last);
        };
        describe_layout(&mut report, layout, r.hot, batch);
        describe_cost(&mut report, &a, s, r.park, r.cache_limit);
        Ok(a)
    })();
    if let (Some(n), Some(b)) = (report["chunk"].as_u64(), report["batch"].as_u64()) {
        report["xtx_prefill"] =
            json!(result.is_ok() && Decoder::xtx_prefill_for(name, n as u32, b as u32));
    }
    report["fits"] = json!(result.is_ok());
    if let Err(e) = &result {
        report["error"] = json!(e);
    }
    (result, report)
}

// Preserve a requested ring exactly. Otherwise reduce the prefill tile
// before considering each smaller ring, keeping the full host history.
fn layouts(r: Runtime, automatic: bool, allow_small: bool) -> impl Iterator<Item = Runtime> {
    let min = if automatic {
        engine::attn::HOT_MIN
    } else {
        r.hot
    };
    (min..=r.hot).rev().step_by(1024).flat_map(move |hot| {
        let layout = Runtime { hot, ..r };
        std::iter::once(layout).chain(allow_small.then_some(Runtime {
            chunk: 1024,
            ..layout
        }))
    })
}

fn describe_layout(report: &mut Value, r: Runtime, requested: u32, batch: u32) {
    report["batch"] = json!(batch);
    report["hot"] = json!(r.hot);
    report["requested_hot"] = json!(requested);
    report["chunk"] = json!(r.chunk);
}

pub(super) fn describe_cost(
    report: &mut Value,
    a: &Admission,
    s: &Snapshot,
    park: u64,
    cache_limit: Option<u64>,
) {
    let c = &a.cost;
    report["layers"] = json!(a.layers);
    report["tensors"] = json!(a.plan.placements.len());
    report["weights"] = json!({"device":a.plan.bytes(Heap::Device),"bar":a.plan.bytes(Heap::Bar),
            "host":a.plan.bytes(Heap::Host)});
    report["need"] = json!({"device":a.need[0],"bar":a.need[1],"host":a.need[2],"ram":a.system});
    report["short_bytes"] = json!({
        "device":a.need[0].saturating_sub(s.effective(0).free()),
        "bar":a.need[1].saturating_sub(s.effective(1).free()),
        "host":a.need[2].saturating_sub(s.effective(2).free()),
        "ram":a.system.saturating_sub(s.ram)
    });
    report["buffers"] = json!({"decoder_including_kv":c.decoder,"kv":c.kv,"slot_bytes":c.slot_bytes,
            "ring_planes":c.ring_planes, "pooled_keys":c.pooled_keys, "gather_ram":c.gather_ram,
            "slots_per_cache":c.slots,"host_kv":c.host_kv,"prefill":c.prefill,"bar":c.bar,
            "checkpoints":c.checkpoints,"park_limit":park,"park_target":c.park_target,"host_cache_limit":cache_limit,
            "ple_mapping":c.ple,"staging":2*engine::weights::STAGING,"vision_device":c.vision_device,
            "vision_host":c.vision_host,"vision_ram":c.vision_ram,"device_keep":c.keep.bytes(),
            "driver_slack":engine::budget::DRIVER_SLACK,"cache_target":c.host_kv+c.checkpoints+c.park_target,
            "weight_reserve":c.reserve,"system_keep":c.host_keep});
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ring_fallback_keeps_the_context_and_respects_overrides() {
        let r = Runtime {
            ctx: 524288,
            hot: 6144,
            q8: true,
            seqs: 1,
            chunk: 2048,
            shortlist: 0,
            row: 0,
            ple: 0,
            reserve: 0,
            cache_limit: None,
            park: 0,
            vision: None,
        };
        let choices = |auto, small| {
            layouts(r, auto, small)
                .map(|layout| {
                    assert_eq!(layout.ctx, r.ctx);
                    assert_eq!(layout.cost().unwrap().host_kv, 5984 << 20);
                    (layout.hot, layout.chunk)
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(choices(false, false), [(6144, 2048)]);
        assert_eq!(choices(false, true), [(6144, 2048), (6144, 1024)]);
        assert_eq!(
            choices(true, false),
            [(6144, 2048), (5120, 2048), (4096, 2048)]
        );
        assert_eq!(
            choices(true, true),
            [
                (6144, 2048),
                (6144, 1024),
                (5120, 2048),
                (5120, 1024),
                (4096, 2048),
                (4096, 1024)
            ]
        );
    }

    #[test]
    fn only_long_contexts_force_admission_and_only_automatic_rings_shrink() {
        for ctx in [65536, 131072, 262144, 393216, 524288, 786432, 1048576] {
            for manual in [true, false] {
                let mut opt = Options::serving();
                opt.ctx = ctx;
                // Fork: --host-expert-layers present opts out of auto admission to the
                // legacy fit-or-fail gate (only long contexts force it); absent, auto
                // admission is the default serving path and enables for every ctx.
                configure(
                    &mut opt,
                    |k| {
                        if k == "--host-expert-layers" && manual {
                            Some("8".to_string())
                        } else {
                            None
                        }
                    },
                    |k| manual && k == "--kv-hot",
                )
                .unwrap();
                assert_eq!(opt.placement.enabled(), !manual || ctx > 262144);
                assert_eq!(opt.placement.report.is_some(), opt.placement.enabled());
                assert_eq!(
                    opt.placement.fixed_hot,
                    manual || std::env::var_os("KV_HOT").is_some()
                );
            }
        }
    }
}
