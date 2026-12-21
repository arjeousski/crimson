use super::*;
use gpu::{Error, Heap};

#[test]
fn only_host_budget_refusal_is_recoverable() {
    let budget = |heap| Error::OutOfBudget {
        heap,
        need: 2,
        free: 1,
    };
    assert_eq!(allow_host_refusal(Ok(7)).unwrap(), Some(7));
    assert_eq!(
        allow_host_refusal::<()>(Err(budget(Heap::Host))).unwrap(),
        None
    );
    for error in [
        budget(Heap::Device),
        budget(Heap::Bar),
        Error::NoMemoryType(Heap::Host),
        Error::DeviceLost("during checkpoint".into()),
    ] {
        let expected = error.to_string();
        let actual = allow_host_refusal::<()>(Err(error)).unwrap_err();
        assert_eq!(actual.to_string(), expected);
    }
}

#[test]
fn headers_belong_to_the_chosen_prefix() {
    let mut s = Session::default();
    s.begin_prompt(
        0,
        header::Incoming {
            headers: Some(vec![1024, 2048]),
            ..Default::default()
        },
    );
    s.pin(3010);
    s.pin(5020);
    s.pin(5020);
    s.set_headers(&[1200, 3600]);
    assert_eq!(s.marks.keep_lens(5030), [3010, 5020, 1024, 2048, 5030]);
    let next = std::mem::take(&mut s.next);
    s.begin_prompt(4000, next);
    assert_eq!(s.marks.keep_lens(4030), [3010, 1200, 3600, 4030]);
    s.begin_prompt(2500, Default::default());
    assert_eq!(s.marks.keep_lens(2600), [1200, 2600]);
    s.clear();
    assert_eq!(s.marks, Marks::default());
}

#[test]
fn prefill_history_follows_the_restored_prefix() {
    let mut s = Session::default();
    s.marks.chunks = vec![0..1024, 1024..1400, 1420..1900];
    let parked = s.marks.clone();
    s.begin_prompt(1024, Default::default());
    assert_eq!(s.marks.chunks, parked.chunks[..1]);
    assert_eq!(parked.chunks.len(), 3);
    s.match_prefill();
    s.clear();
    assert!(!s.next.match_prefill);
    assert!(s.marks.chunks.is_empty());
}

#[test]
fn side_fork_survives_a_followup_and_retry() {
    let mut s = Session::default();
    let mut enter = |start, fork, end| {
        s.set_headers(&[2048]);
        s.side_boundary(fork);
        let next = std::mem::take(&mut s.next);
        s.begin_prompt(start, next);
        let (keep, _) = s.keep(end, true);
        s.pin(end);
        keep
    };
    let fork = 131063;
    assert!(enter(0, fork, fork + 8).contains(&fork));
    // At 128K the checkpoint table is full. Without explicit protection,
    // eviction merges the tiny gap just before the old assistant header.
    let keep = enter(fork + 100, fork + 350, fork + 358);
    assert!(keep.contains(&fork));
    assert!(enter(fork + 8, fork, fork + 8).contains(&fork));
    let new = enter(0, 511, 519);
    assert!(!new.contains(&fork));
}

#[test]
fn full_slot_table_keeps_headers_pins_and_resume() {
    let l: Vec<_> = (1..=CKPT_SLOTS as u32).collect();
    let m = Marks {
        lease: None,
        pins: vec![3, 4],
        headers: vec![1, 2],
        chunks: vec![],
        side: vec![],
    };
    let mut keep = m.keep_lens(25);
    keep.push(5);
    assert_eq!(shelf::checkpoint_victim(&l, |n| keep.contains(&n)), Some(5));
    assert_eq!(shelf::checkpoint_victim(&l, |_| true), None);
}

fn run_prompt(
    w: &model::Weights,
    dec: &mut Decoder,
    sess: &mut Session,
    ids: &[u32],
    headers: &[usize],
) -> Generated {
    sess.set_headers(headers);
    generate_in(
        w,
        dec,
        sess,
        ids,
        None,
        Config {
            n: 1,
            depth: Depth::Off,
            params: crate::sample::SampleParams::greedy(),
            eog: &[],
            tamper: None,
            first_logits: true,
            prompt_window: true,
            prefill: true,
            ckpt_every: 1024,
            ckpt_gen: 0,
            park: 3,
            on_tokens: None,
            cancel: None,
            round_log: false,
            suffix: None,
            images: &[],
        },
    )
    .unwrap()
}

/// Two resident seats, a full checkpoint table, and three distinct tool headers.
/// Leave exactly enough room for A's two headers, two prompt ends and sequence end.
#[test]
#[ignore = "needs the GPU"]
fn checkpoint_ownership() {
    if !crate::gpu_test_room() {
        return;
    }
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let gpu = gpu::Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&gpu, &w.model, 1 << 30).unwrap();
    let (ctx, hot) = crate::decode::seq_room(65536, true, 2);
    let mut dec = Decoder::with_seqs(
        &gpu,
        &dw,
        ctx,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
        hot,
        false,
        2,
    )
    .unwrap();
    let mut s = Session::for_decoder(&dec);
    let a = vec![42; 26001];
    let h = [1024, 2048];
    run_prompt(&w, &mut dec, &mut s, &a[..4097], &h);
    let original = run_prompt(&w, &mut dec, &mut s, &a, &h);
    assert_eq!(dec.checkpoints().len(), CKPT_SLOTS);
    let end = s.fed as u32;
    let budget = dec.park_payload(end) + 4 * u64::from(end) + 5 * dec.checkpoint_bytes();
    s.set_park_budget(budget);
    let b = run_prompt(&w, &mut dec, &mut s, &[43; 2049], &[1536]);
    assert!(b.stats.switched && !b.stats.parked);
    let c = run_prompt(&w, &mut dec, &mut s, &[44; 2050], &[1200]);
    assert!(c.stats.switched && c.stats.parked);
    assert_eq!(c.stats.thinned, CKPT_SLOTS - 5);
    assert_eq!(s.parked_bytes(), budget);
    check_accounting(&s, &dec);
    let used = dec.host_cache_memory().total_bytes;
    dec.set_host_cache_budget(Some(used)).unwrap();
    assert_eq!(s.shelf[0].p.checkpoints(), [1024, 2048, 4096, 26000, end]);
    assert_eq!(s.marks.headers, [1200]);
    let restored = run_prompt(&w, &mut dec, &mut s, &a, &h);
    assert!(restored.stats.unparked);
    assert_eq!(restored.stats.reused, 26000);
    assert_eq!(s.marks.headers, h);
    assert_eq!(s.marks.pins, [4096, 26000]);
    assert_eq!(s.shelf[0].marks.headers, [1536]);
    check_accounting(&s, &dec);
    let m = dec.host_cache_memory();
    assert!(m.reclaimed_bytes > 0 && m.total_bytes <= used);
    assert_eq!(original.tokens, restored.tokens);
    assert!(original.first_logits == restored.first_logits);
    s.destroy(&mut dec);
    dec.destroy();
    dw.free(&gpu);
}

fn check_accounting(s: &Session, d: &Decoder) {
    let m = s.cache_memory(d);
    let b = m.buffers;
    assert_eq!(
        b.total_bytes,
        b.resident_kv_bytes
            + b.spare_kv_bytes
            + b.active_checkpoint_bytes
            + b.free_checkpoint_bytes
            + m.parked_payload_bytes
            + m.parked_plane_bytes
    );
    assert_eq!(
        s.parked_bytes(),
        m.parked_token_bytes + m.parked_payload_bytes
    );
}

#[test]
#[ignore = "needs the GPU"]
fn host_cache_pressure() {
    if !crate::gpu_test_room() {
        return;
    }
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let gpu = gpu::Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&gpu, &w.model, 1 << 30).unwrap();
    let before = gpu.held(Heap::Host).bytes;
    let mut dec = Decoder::with_tier(
        &gpu,
        &dw,
        65536,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
        4096,
    )
    .unwrap();
    let mut s = Session::default();
    let ids = [42; 4609];
    let a = run_prompt(&w, &mut dec, &mut s, &ids, &[]);
    let active = dec.host_cache_memory();
    assert_eq!(active.resident_kv_bytes, 748 << 20);
    assert!(
        dec.set_host_cache_budget(Some(active.total_bytes - 1))
            .is_err()
    );
    let payload = dec.park_payload(s.fed as u32);
    let planes = active.resident_kv_bytes;
    let limit = active.total_bytes + payload + planes;
    // The destination fits exactly. The end checkpoint doesn't. All the new
    // allocations must be released and all original checkpoints stay valid.
    dec.set_host_cache_budget(Some(limit)).unwrap();
    let mut st = Stats::default();
    let held = dec.checkpoints();
    assert_eq!(
        s.park_live_with_stats(&mut dec, 3, &mut st).unwrap(),
        ParkOutcome::Refused
    );
    assert!(
        matches!(st.cache_events.as_slice(), [CacheEvent::Park(p)] if p.reason=="host_cache_budget")
    );
    assert_eq!(dec.checkpoints(), held);
    let m = dec.host_cache_memory();
    assert_eq!(
        (m.total_bytes, m.peak_bytes, m.refusals),
        (active.total_bytes, limit, 1)
    );
    assert_eq!(gpu.held(Heap::Host).bytes - before, m.total_bytes);
    let limit = limit + dec.checkpoint_bytes();
    dec.set_host_cache_budget(Some(limit)).unwrap();
    assert_eq!(s.park_live(&mut dec, 3).unwrap(), ParkOutcome::Parked);
    s.clear();
    assert_eq!(dec.host_cache_memory().total_bytes, limit);
    check_accounting(&s, &dec);
    let b = run_prompt(&w, &mut dec, &mut s, &ids, &[]);
    assert_eq!(b.stats.reused, ids.len() - 1);
    assert_eq!(a.tokens, b.tokens);
    assert!(a.first_logits == b.first_logits);
    assert_eq!(dec.host_spare_bytes(), planes);
    check_accounting(&s, &dec);
    // Filling the active checkpoint table should reclaim idle planes first.
    let mut longer = ids.to_vec();
    longer.resize(8193, 42);
    run_prompt(&w, &mut dec, &mut s, &longer, &[]);
    let final_mem = dec.host_cache_memory();
    assert_eq!(final_mem.reclaimed_bytes, planes);
    assert_eq!(final_mem.spare_kv_bytes, 0);
    assert_eq!(final_mem.peak_bytes, limit);
    assert_eq!(gpu.held(Heap::Host).bytes - before, final_mem.total_bytes);
    check_accounting(&s, &dec);
    s.destroy(&mut dec);
    dec.destroy();
    assert_eq!(gpu.held(Heap::Host).bytes, before);
    dw.free(&gpu);
}
