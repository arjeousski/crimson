//! CPU-02 through CPU-07. The offline runner requires both stock shards.
use engine::budget::{Runtime, Snapshot};
use engine::weights::{self, SpillOrder};
use gpu::{Heap, HeapBudget};

const GIB: u64 = 1 << 30;
fn heap(gib: u64) -> HeapBudget {
    HeapBudget {
        size: gib * GIB,
        budget: gib * GIB,
        usage: 0,
    }
}
fn snapshot(shared: bool) -> Snapshot {
    Snapshot {
        indices: [0, u32::from(!shared), 2],
        raw: [heap(24), heap(if shared { 24 } else { 1 }), heap(32)],
        ram: 60 * GIB,
        cap: None,
    }
}
fn profile() -> Runtime {
    Runtime {
        ctx: 65536,
        hot: 65536,
        q8: true,
        seqs: 1,
        chunk: 1024,
        shortlist: 0,
        row: 0,
        ple: 11_520_258_240,
        reserve: GIB,
        cache_limit: None,
        park: 4 * GIB,
        vision: None,
    }
}
fn model() -> Option<gguf::Model> {
    if gguf::locate::model().is_none() {
        assert!(
            std::env::var_os("RDNA3_REQUIRE_MODEL").is_none(),
            "missing shards"
        );
        eprintln!("missing shards, skipped");
        return None;
    }
    Some(gguf::Model::open(gguf::locate::model_path()).unwrap())
}

#[test]
fn permutations_move_only_complete_triples() {
    let Some(m) = model() else { return };
    let order = SpillOrder::parse(
        &(0..40)
            .rev()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(","),
    )
    .unwrap();
    for bar in [true, false] {
        assert_eq!(order.plan(&m, bar, 0), weights::plan_with(&m, bar));
        for n in 0..=40 {
            let p = order.plan(&m, bar, n);
            let mut seen = std::collections::HashSet::new();
            let mut ends = vec![0; p.arenas.len()];
            let mut triples = [0; 40];
            assert_eq!(p.placements.len(), 911);
            for t in p.placements {
                assert!(seen.insert(t.tensor));
                let (h, size) = p.arenas[t.arena];
                assert_eq!(t.heap, h);
                assert!(size <= gpu::ARENA_MAX && size % 256 == 0 && t.offset % 256 == 0);
                assert!(ends[t.arena] <= t.offset);
                ends[t.arena] = t.offset + t.bytes;
                assert!(ends[t.arena] <= size);
                let name = &m.tensors()[t.tensor].name;
                if h == Heap::Host {
                    let parts: Vec<_> = name.split('.').collect();
                    assert_eq!(parts[0], "blk");
                    let id = parts[1].parse::<usize>().unwrap();
                    assert!(id >= 40 - n && id < 40);
                    assert!(matches!(
                        parts[2],
                        "ffn_up_exps" | "ffn_down_exps" | "ffn_gate_exps"
                    ));
                    triples[id] += 1;
                }
            }
            assert!(triples[40 - n..].iter().all(|&n| n == 3));
        }
    }
    for bad in ["", "41", "0,0", "0,1", "x", "-1"] {
        assert!(SpillOrder::parse(bad).is_err());
    }
}
#[test]
fn every_spill_boundary() {
    let Some(m) = model() else { return };
    let cost = profile().cost().unwrap();
    let order = SpillOrder::default();
    for shared in [true, false] {
        let full = snapshot(shared);
        for n in 0..=40 {
            let a = cost.choose(&m, &full, Some(n), &order).unwrap();
            // Merged-heap gate (Cost::price): weights fit against max(local,
            // reserve) only. BAR tensors are absorbed by pool sizing on a shared
            // heap and DRIVER_SLACK is dropped, so the device need charges neither
            // (see price()'s comment). reserve is GIB in this profile.
            assert_eq!(
                a.need[0],
                a.plan.bytes(Heap::Device)
                    + (cost.decoder + cost.prefill + gpu::DEVICE_KEEP).max(GIB)
            );
            for size in [16, 20, 24] {
                for free in [a.need[0] - 1, a.need[0], a.need[0] + 1] {
                    if free > size * GIB {
                        continue;
                    }
                    let mut s = full;
                    s.raw[0] = heap(size);
                    s.raw[0].usage = size * GIB - free;
                    if shared {
                        s.raw[1] = s.raw[0];
                    }
                    assert_eq!(a.check(&s).is_ok(), free >= a.need[0]);
                    let auto = cost.choose(&m, &s, None, &order);
                    let expected = n + usize::from(free < a.need[0]);
                    if expected > 40 {
                        assert!(auto.is_err());
                    } else {
                        assert_eq!(auto.unwrap().layers.len(), expected);
                    }
                }
            }
        }
        assert!(cost.choose(&m, &full, Some(41), &order).is_err());
    }
    let mut s = snapshot(false);
    s.raw[1].budget = cost.bar;
    let a = cost.choose(&m, &s, None, &order).unwrap();
    assert_eq!(a.plan.bytes(Heap::Bar), 0);
    s.raw[1].budget -= 1;
    assert!(
        cost.choose(&m, &s, None, &order)
            .unwrap_err()
            .contains("BAR")
    );
}
#[test]
fn physical_cap_and_missing_budget() {
    let Some(m) = model() else { return };
    let c = profile().cost().unwrap();
    let order = SpillOrder::default();
    for cap in [
        None,
        Some(24 * GIB),
        Some(25 * GIB),
        Some(20 * GIB),
        Some(16 * GIB),
    ] {
        let mut s = snapshot(true);
        s.cap = cap;
        assert_eq!(s.effective(0).free(), cap.unwrap_or(24 * GIB).min(24 * GIB));
        assert_eq!(s.effective(2).free(), 32 * GIB);
        let a = c.choose(&m, &s, None, &order).unwrap();
        // Fork gate charges device need = weights + max(local,reserve) only (BAR
        // absorbed by pool sizing on a shared heap). Measured all-device need for
        // this profile is 21_633_470_720 B (~20.1 GiB): the full model fits on
        // device iff effective free clears it, so a 20 GiB cap falls just short and
        // spills one layer, while None/24/25 GiB caps fit. (Upstream's combined
        // check needed ~24 GiB; the fork gate is leaner but still above 20.)
        assert_eq!(
            a.layers.is_empty(),
            cap.unwrap_or(u64::MAX) >= 21_633_470_720
        );
        assert!(a.need[0] <= s.effective(0).free());
    }
    let mut s = snapshot(false);
    s.raw[0].budget = 0;
    assert!(c.choose(&m, &s, None, &order).is_err());
    s.raw[0].size = 0;
    assert!(c.choose(&m, &s, None, &order).is_err());
}
#[test]
fn host_ram_and_heap_are_independent() {
    let Some(m) = model() else { return };
    let order = SpillOrder::default();
    let c = Runtime {
        cache_limit: Some(0),
        ..profile()
    }
    .cost()
    .unwrap();
    let mut s = snapshot(false);
    let a = c.choose(&m, &s, Some(22), &order).unwrap();
    assert_eq!(
        a.need[2],
        a.plan.bytes(Heap::Host) + GIB + 2 * weights::STAGING
    );
    assert_eq!(a.need[2], 10 * GIB + GIB / 16);
    s.raw[2].budget = 7498 * GIB / 1000;
    assert!(
        c.choose(&m, &s, Some(22), &order)
            .unwrap_err()
            .contains("host:")
    );
    s.raw[2].budget = a.need[2];
    s.ram = a.system;
    a.check(&s).unwrap();
    s.ram -= 1;
    assert!(a.check(&s).unwrap_err().contains("system RAM"));
    for alias in [0, 1] {
        s.indices[2] = alias;
        assert!(
            c.choose(&m, &s, None, &order)
                .unwrap_err()
                .contains("separate")
        );
    }
}
#[test]
fn decoder_geometry() {
    for ctx in [65536, 98304, 131072, 262144] {
        for q8 in [true, false] {
            for seqs in [1, 2] {
                for chunk in [1024, 2048] {
                    for vision in [None, Some((1234567, 850 << 20, 60 << 20))] {
                        let (cells, hot) = engine::decode::seq_room(ctx, q8, seqs);
                        for h in [hot, 4096, cells.min(65536)] {
                            let r = Runtime {
                                ctx: cells,
                                hot: h,
                                q8,
                                seqs,
                                chunk,
                                vision,
                                shortlist: 49152,
                                row: 1680,
                                ..profile()
                            };
                            let c = r.cost().unwrap();
                            assert!(c.decoder > c.kv + c.slot_bytes);
                            assert_eq!(c.host_kv > 0, h < cells);
                            assert_eq!(
                                c.prefill,
                                engine::decode::Decoder::prefill_plan_for_ring(cells, h, chunk)
                                    .bytes()
                            );
                            assert_eq!(
                                c.decoder + c.host_kv + engine::decode::STEP_BYTES,
                                engine::decode::text_buffers(cells, h, q8, seqs).unwrap()
                                    + 49152 * 1680
                            );
                            assert_eq!(c.vision_host > 0, vision.is_some());
                        }
                    }
                }
            }
        }
    }
    for r in [
        Runtime {
            hot: 3,
            ..profile()
        },
        Runtime {
            seqs: 3,
            ..profile()
        },
        Runtime {
            chunk: 1025,
            ..profile()
        },
        Runtime {
            hot: 4096,
            cache_limit: Some(1),
            ..profile()
        },
    ] {
        assert!(r.cost().is_err());
    }
}
#[test]
fn resnapshot_before_upload_and_on_reload() {
    let Some(m) = model() else { return };
    let c = profile().cost().unwrap();
    let order = SpillOrder::default();
    let mut s = snapshot(false);
    let a = c.choose(&m, &s, None, &order).unwrap();
    assert_eq!(a.plan, weights::plan(&m));
    s.raw[0].budget = a.need[0] - 1;
    assert!(a.check(&s).is_err());
    assert_eq!(c.choose(&m, &s, None, &order).unwrap().layers, vec![0]);
    assert!(c.choose(&m, &s, Some(0), &order).is_err());
    s.raw[0].budget += 1;
    a.check(&s).unwrap();
}

#[test]
fn serving_tensor_set_matches_the_selected_depth() {
    let Some(m) = model() else { return };
    let order = SpillOrder::default();
    let cost = profile().cost().unwrap();
    for shared in [true, false] {
        let s = snapshot(shared);
        for n in 0..=40 {
            for mtp in [true, false] {
                let a = cost.choose_serving(&m, &s, Some(n), &order, mtp).unwrap();
                assert_eq!(a.plan, weights::serving_plan(&m, true, n, mtp));
                assert_eq!(a.plan.placements.len(), if mtp { 911 } else { 881 });
                let draft: Vec<_> = a
                    .plan
                    .placements
                    .iter()
                    .filter(|p| m.tensors()[p.tensor].name.starts_with("blk.40."))
                    .collect();
                assert_eq!(draft.len(), if mtp { 30 } else { 0 });
                assert!(draft.iter().all(|p| p.heap == Heap::Device));
            }
        }
        // Fork gate shifts the fit boundary down ~0.4 GiB (BAR no longer charged
        // against device need on a shared heap), so no integer-GiB cap leaves text
        // fitting while full spills. Assert the capacity response directly: at a
        // roomy cap both fit; at a tight cap both spill, with full (MTP blk.40)
        // needing at least as many host layers as text.
        let mut capped = s;
        capped.cap = Some(24 * GIB);
        assert!(
            cost.choose_serving(&m, &capped, None, &order, true)
                .unwrap()
                .layers
                .is_empty()
        );
        capped.cap = Some(16 * GIB);
        let full = cost
            .choose_serving(&m, &capped, None, &order, true)
            .unwrap();
        let text = cost
            .choose_serving(&m, &capped, None, &order, false)
            .unwrap();
        assert!(!text.layers.is_empty());
        assert!(full.layers.len() >= text.layers.len());
    }
}

#[test]
fn optional_cache_shrinks_before_mandatory_load_is_refused() {
    let Some(m) = model() else { return };
    let c = profile().cost().unwrap();
    let order = SpillOrder::default();
    let mut s = snapshot(false);
    let all = c.choose(&m, &s, Some(18), &order).unwrap();
    let weights = all.plan.bytes(Heap::Host);
    let keep = engine::decode::HOST_KEEP;
    let slot = engine::decode::checkpoint_capacity(1) / engine::decode::CKPT_SLOTS as u64;
    assert_eq!(all.need[2], weights + keep + c.checkpoints + c.park_target);
    s.raw[2].budget = weights + keep + c.checkpoints + GIB;
    let reduced = all.recheck(&s).unwrap();
    assert_eq!(reduced.cost.checkpoints, c.checkpoints);
    assert_eq!(reduced.cost.park_target, GIB);
    s.raw[2].budget = weights + keep + 2 * slot - 1;
    let one = reduced.recheck(&s).unwrap();
    assert_eq!((one.cost.checkpoints, one.cost.park_target), (slot, 0));
    s.raw[2].budget = 10 * GIB;
    s.raw[0].budget = one.need[0];
    let none = c.choose(&m, &s, None, &order).unwrap();
    assert_eq!(none.layers.len(), 18);
    assert_eq!((none.cost.checkpoints, none.cost.park_target), (0, 0));
    s.raw[2].budget = none.need[2] - 1;
    assert!(
        c.choose(&m, &s, None, &order)
            .unwrap_err()
            .contains("host:")
    );
    s.raw[2] = heap(32);
    s.ram = none.system;
    let low = c.choose(&m, &s, None, &order).unwrap();
    // Host PLE gathers overlap checkpoints during serving after staging is gone.
    let available = 2 * weights::STAGING - c.gather_ram;
    assert_eq!(
        (low.cost.checkpoints, low.cost.park_target),
        (available / slot * slot, 0)
    );
    assert_eq!(low.system, none.system);
    s.ram -= 1;
    assert!(
        c.choose(&m, &s, None, &order)
            .unwrap_err()
            .contains("system RAM")
    );
}

#[test]
fn auto_count_stays_fixed_and_uncapped_xtx_does_not_spill() {
    use engine::budget::auto_count;
    let xtx = "AMD Radeon RX 7900 XTX (RADV NAVI31)";
    assert_eq!(auto_count(xtx, None, None), Some(0));
    assert_eq!(auto_count(xtx, Some(16 * GIB), None), None);
    for other in ["RX 7900 XT", "RX 7900 XTXM", "RX 7800 XT"] {
        assert_eq!(auto_count(other, None, None), None);
        assert_eq!(auto_count(other, None, Some(12)), Some(12));
    }
}

#[test]
fn ordinary_device_reserve_matches_planned_two_seat_load() {
    let Some(m) = model() else { return };
    for (ctx, hot) in [(65536, 65536), (262144, 41984), (262144, 65536)] {
        let runtime = Runtime {
            ctx,
            hot,
            seqs: 2,
            ..profile()
        };
        let mut cost = runtime.cost().unwrap();
        assert_eq!(
            cost.kv,
            22 * engine::attn::AttnCache::bytes_hot(ctx, true, hot)
        );
        assert_eq!(
            cost.slot_bytes,
            22 * engine::attn::AttnCache::slot_bytes(
                ctx,
                true,
                engine::attn::seq_slots(ctx, hot, 2)
            )
        );
        let one = Runtime { seqs: 1, ..runtime }.cost().unwrap();
        assert!(cost.decoder > one.decoder);
        for shared in [true, false] {
            let mut s = snapshot(shared);
            let plan = cost
                .choose(&m, &s, Some(12), &SpillOrder::default())
                .unwrap();
            // Fork merged-heap gate: device need charges weights + reserve only;
            // BAR-resident tensors are absorbed by MoE pool sizing at load, so they
            // are not added here (charging them double-counts and tips one extra
            // layer to host vs the tuned serving geometry).
            let weights = plan.plan.bytes(Heap::Device);
            assert_eq!(plan.need[0], weights + cost.device_reserve(shared).unwrap());
            s.raw[0].budget = plan.need[0] - 1;
            if shared {
                s.raw[1] = s.raw[0];
            }
            assert!(plan.check(&s).unwrap_err().contains("short 1 bytes"));
        }
        let base = cost.device_reserve(true).unwrap();
        cost.keep = gpu::DeviceKeep::from_mib(64).unwrap();
        assert_eq!(base - cost.device_reserve(true).unwrap(), 192 << 20);
        cost.reserve = u64::MAX;
        // Fork gate: device_reserve is a plain max (no additive overflow path);
        // an out-of-range reserve surfaces as price()'s checked_add overflow.
        assert_eq!(cost.device_reserve(false).unwrap(), u64::MAX);
    }
}

fn tier(ctx: u32) -> Runtime {
    Runtime {
        ctx,
        hot: engine::attn::kv_hot(ctx, true),
        ..profile()
    }
}

#[test]
fn tiered_q8_plans_count_separate_planes_and_last_addresses() {
    use engine::attn::{AttnCache, HOT_MIN};
    for (ctx, host_mib, pooled_mib) in [
        (262144, 2992, 176),
        (393216, 4488, 264),
        (524288, 5984, 352),
        (786432, 8976, 528),
        (1048576, 11968, 704),
    ] {
        let r = tier(ctx);
        assert!(r.hot >= HOT_MIN && r.hot.is_multiple_of(1024) && r.hot < ctx);
        if ctx == 262144
            && ["KV_HOT", "KV_SLOTS"]
                .iter()
                .all(|k| std::env::var_os(k).is_none())
        {
            assert_eq!(r.hot, 106496);
            assert_eq!(engine::decode::seq_room(ctx, true, 2), (ctx, 41984));
        }
        let cost = r.cost().unwrap();
        assert_eq!(cost.host_kv, host_mib << 20);
        assert_eq!(cost.pooled_keys, pooled_mib << 20);
        assert_eq!(cost.kv, cost.ring_planes + cost.pooled_keys + 11 * 2048);
        assert_eq!(cost.host_kv, 11 * AttnCache::host_bytes(ctx, true));
        assert!(AttnCache::host_bytes(ctx, true) <= gpu::ARENA_MAX);
        assert!(cost.prefill <= gpu::ARENA_MAX);
        // A separate Vulkan allocation per cache. The address crosses 2^31
        // and 2^32 even though its relative cell offset remains in range.
        for boundary in [1u64 << 31, 1u64 << 32] {
            let a = AttnCache {
                host: boundary - 256,
                hot: r.hot,
                ..AttnCache::plain(ctx, boundary - 256, true)
            };
            let last = u64::from(ctx - 1) * AttnCache::cell_bytes(true) + 543;
            assert_eq!(a.hk() + last, a.hv() - 1);
            assert_eq!(a.hv() + last, a.host + AttnCache::host_bytes(ctx, true) - 1);
            assert_eq!(
                a.ring() + 2048,
                a.base + AttnCache::bytes_hot(ctx, true, r.hot)
            );
        }
        for hot in [HOT_MIN, ctx - 1024] {
            let c = Runtime { hot, ..r }.cost().unwrap();
            assert_eq!(c.host_kv, cost.host_kv);
            assert_eq!(c.ring_planes, 11968 * u64::from(hot));
        }
    }
}

#[test]
fn reject_unsupported_or_overflowing_geometry_without_allocation() {
    for ctx in [
        0,
        131073,
        196608,
        262145,
        327680,
        393215,
        393217,
        458752,
        524287,
        524289,
        655360,
        786431,
        786433,
        917504,
        1048575,
        1048577,
        u32::MAX,
    ] {
        assert_eq!(engine::decode::seq_room(ctx, true, 1), (0, 0));
        assert!(engine::decode::text_buffers(ctx, 4096, true, 1).is_err());
        assert!(
            Runtime {
                ctx,
                hot: 4096,
                ..profile()
            }
            .cost()
            .is_err(),
            "{ctx}"
        );
    }
    for ctx in [393216, 524288, 786432, 1048576] {
        let r = tier(ctx);
        for bad in [
            Runtime { q8: false, ..r },
            Runtime { seqs: 2, ..r },
            Runtime { hot: ctx, ..r },
            Runtime {
                hot: ctx + 1024,
                ..r
            },
            Runtime { hot: 4095, ..r },
            Runtime { hot: 4097, ..r },
        ] {
            assert!(bad.cost().is_err(), "{bad:?}");
            assert!(engine::decode::text_buffers(bad.ctx, bad.hot, bad.q8, bad.seqs).is_err());
        }
        for seats in [0, 2, 3, usize::MAX] {
            assert_eq!(engine::decode::seq_room(ctx, true, seats), (0, 0));
            assert!(engine::decode::text_buffers(ctx, 4096, true, seats).is_err());
        }
        assert!(engine::decode::text_buffers(ctx, 4096, true, 1).is_ok());
    }
    assert_eq!(
        engine::attn::seq_room(262144, true, usize::MAX, u64::MAX),
        (0, 0)
    );
    if std::env::var_os("KV_HOT").is_none() {
        assert_eq!(engine::attn::seq_room(262144, true, 2, u64::MAX), (0, 0));
    }
    assert_eq!(engine::attn::kv_hot(u32::MAX, true), 0);
}

#[test]
fn deep_plans_check_all_heaps_before_upload() {
    let Some(m) = model() else { return };
    let order = SpillOrder::default();
    for ctx in [262144, 393216, 524288, 786432, 1048576] {
        let r = tier(ctx);
        let c = Runtime {
            cache_limit: Some(r.cost().unwrap().host_kv),
            ..r
        }
        .cost()
        .unwrap();
        for shared in [true, false] {
            let s = snapshot(shared);
            let a = c.choose(&m, &s, Some(0), &order).unwrap();
            assert_eq!(a.need[2], c.host_kv + c.host_keep);
            assert_eq!(a.system, c.host_kv + c.host_keep + c.ple + c.gather_ram);
            for i in 0..3 {
                if a.need[i] == 0 {
                    continue;
                }
                let mut short = s;
                short.raw[i].budget = a.need[i] - 1;
                if shared {
                    short.raw[1] = short.raw[0]
                }
                assert!(a.check(&short).unwrap_err().contains("short 1 bytes"));
                short.raw[i].budget += 1;
                if shared {
                    short.raw[1] = short.raw[0]
                }
                a.check(&short).unwrap();
            }
            let mut short = s;
            short.ram = a.system - 1;
            assert!(
                c.choose(&m, &short, Some(0), &order)
                    .unwrap_err()
                    .contains("system RAM")
            );
            short = s;
            short.cap = Some(a.need[0] - 1);
            assert!(
                c.choose(&m, &short, Some(0), &order)
                    .unwrap_err()
                    .contains("device")
            );
            assert!(
                Runtime { ple: u64::MAX, ..r }
                    .cost()
                    .unwrap()
                    .choose(&m, &s, Some(0), &order)
                    .is_err()
            );
        }
    }
}

#[test]
fn routed_batch_replaces_scratch_and_reserves_each_heap_once() {
    use engine::decode::Decoder;
    let r = Runtime {
        chunk: 2048,
        ..tier(262144)
    };
    for bad in [0, 1024, 3072, 6144, 8193, u32::MAX] {
        assert!(r.cost_with_batch(bad).is_err());
    }
    for batch in [4096u32, 8192] {
        let minimum = (batch + 6208).next_multiple_of(1024);
        assert!(
            Runtime {
                hot: minimum - 1024,
                ..r
            }
            .cost_with_batch(batch)
            .is_err()
        );
        let c = Runtime { hot: minimum, ..r }
            .cost_with_batch(batch)
            .unwrap();
        assert_eq!(c.gather_ram, u64::from(batch) * 2 * 2048 * 4);
        assert_eq!(
            c.prefill,
            Decoder::prefill_batch_plan(r.ctx, r.chunk, batch).bytes()
        );
        assert_eq!(
            c.bar,
            engine::decode::STEP_BYTES
                + Decoder::prefill_bar_bytes(batch).next_multiple_of(gpu::ALIGN)
        );
    }
    let Some(m) = model() else { return };
    let order = SpillOrder::default();
    for shared in [true, false] {
        let s = snapshot(shared);
        for batch in [2048, 4096, 8192] {
            let c = r.cost_with_batch(batch).unwrap();
            let a = c.choose(&m, &s, Some(0), &order).unwrap();
            let bar = a.plan.bytes(Heap::Bar) + c.bar;
            // Fork gate: device_reserve is a plain max -- no additive bar/slack path.
            assert_eq!(
                a.need[0],
                a.plan.bytes(Heap::Device) + c.device_reserve(shared).unwrap()
            );
            assert_eq!(a.need[1], if shared { 0 } else { bar });
        }
    }
}
