//! Tiered K/V cache against the plain one (TODO T2), bit for bit: one scenario through a decoder with
//! every cell on the card and through decoders whose K/V planes are rings of 4,096 and 8,192 cells with
//! the history in host memory (65536 context; Q8_0 cells, and F16 cells with the small ring). Every
//! logit row the scenario reads must be the same in all of them.
//!
//! Scenario A (trunk caches), on the long prompt: prefill of 6,000 tokens (the ring of 4,096 turns
//! over; cells older than the ring less 2,048 come from host memory); plain steps; 40 windows of 1–4
//! columns of which a prefix is accepted and the rest are wrong tokens; a checkpoint; 4,096 more
//! tokens; a restore of the checkpoint (the ring is refilled from host memory), whose next step must
//! repeat the one taken before; park, another sequence of 5,000 tokens in the same decoder, unpark and
//! restore; then (TODO T5) park again, go on inside the parked sequence from its checkpoint
//! ([`Decoder::restore_from`]), and bring it back once more. Both sequences are longer than the ring of
//! 4,096 cells, which hands the host blocks over, and shorter than the one of 8,192, which copies the
//! cells. Scenario B (MTP cache): prefill of 5,120 tokens with MTP cells, then drafts of depth 2
//! between plain steps.
//!
//! `cargo test -p engine --release --test tier -- --ignored --nocapture`

use engine::decode::{Decoder, pf_max};
use engine::sample::{N_VOCAB, SampleParams};
use engine::spec::{Config, Depth, Generated, Session, generate_in};
use engine::weights::load;
use gpu::Gpu;
use std::hash::{Hash, Hasher};

const CTX: u32 = 65536;

fn hash(v: &[f32]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for x in v {
        x.to_bits().hash(&mut h);
    }
    h.finish()
}

/// Waits until the device heap has `want` bytes free again (less 32 MiB), at most 60 s: the memory of a
/// decoder that was just destroyed comes back with a delay (2026-12-09: the second decoder of
/// `shallow_equals_ring` found 0.33 GiB free where the first had found everything), and beside a full
/// desktop the next one does not fit until it has.
fn settle(g: &Gpu, want: u64) {
    let t = std::time::Instant::now();
    let free = || g.budget(gpu::Heap::Device).unwrap().free();
    while free() + (32 << 20) < want && t.elapsed().as_secs() < 60 {
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    if t.elapsed().as_millis() >= 250 {
        println!(
            "waited {:.1} s for the card's memory: {} of {} MiB free",
            t.elapsed().as_secs_f64(),
            free() >> 20,
            want >> 20
        );
    }
}

/// Every logit row the scenario reads, as (what, hash).
fn scenario(dec: &mut Decoder, w: &model::Weights, ids: &[u32]) -> Vec<(String, u64)> {
    let greedy = SampleParams::greedy();
    let mut rec: Vec<(String, u64)> = Vec::new();
    let rows = model::ple::rows_for_sequence(&w.cfg, ids);
    let ples = |p: usize, n: usize| -> Vec<f32> {
        rows[p..p + n]
            .iter()
            .flat_map(|r| model::ple::embedding(w, r))
            .collect()
    };
    let prefill =
        |dec: &mut Decoder, toks: &[u32], pl: &dyn Fn(usize, usize) -> Vec<f32>, mtp: bool| {
            let mut pos = 0;
            while pos < toks.len() {
                let n = (toks.len() - pos).min(pf_max() as usize);
                dec.prefill(&toks[pos..pos + n], pos as u32, &pl(pos, n), mtp)
                    .unwrap();
                pos += n;
            }
        };
    let step = |dec: &mut Decoder, rec: &mut Vec<(String, u64)>, pos: usize, what: &str| {
        dec.step(ids[pos], pos as u32, &ples(pos, 1), &greedy)
            .unwrap();
        rec.push((format!("{what} {pos}"), hash(&dec.logits().unwrap())));
    };

    // ---- A: trunk caches
    dec.reset().unwrap();
    prefill(dec, &ids[..6000], &ples, false);
    let mut pos = 6000;
    for _ in 0..24 {
        step(dec, &mut rec, pos, "step");
        pos += 1;
    }
    for i in 0..40usize {
        let cols = 1 + i % 4;
        let keep = (i * 7) % (cols + 1);
        let mut toks = Vec::new();
        let mut pl = Vec::new();
        for c in 0..cols {
            if c < keep {
                toks.push(ids[pos + c]);
                pl.extend(ples(pos + c, 1));
            } else {
                // a wrong token after the tokens before it in the window
                let t = ids[(pos + c + 4321) % ids.len()];
                let prev = |k: usize| {
                    (pos + c >= k).then(|| {
                        toks.get(c.wrapping_sub(k))
                            .copied()
                            .unwrap_or(ids[pos + c - k])
                    })
                };
                pl.extend(model::ple::embedding(
                    w,
                    &model::ple::rows(&w.cfg, t, [prev(1), prev(2)]),
                ));
                toks.push(t);
            }
        }
        dec.window(&toks, pos as u32, &pl, &vec![greedy; cols])
            .unwrap();
        for c in 0..keep {
            rec.push((
                format!("window {i} column {c} at {}", pos + c),
                hash(&dec.window_logits(c as u32).unwrap()),
            ));
        }
        dec.accept(keep as u32);
        pos += keep;
    }
    step(dec, &mut rec, pos, "step after the windows");
    pos += 1;
    let p1 = pos;
    dec.checkpoint(p1 as u32, None).unwrap();
    step(dec, &mut rec, p1, "step at the checkpoint");
    pos += 1;
    {
        // At PF_MAX_TOK=4096 this overwrites the entire small ring at an unaligned start.
        let (from, n) = (pos, 4096);
        let pl = |p: usize, k: usize| ples(from + p, k);
        let mut at = 0;
        while at < n {
            let k = (n - at).min(pf_max() as usize);
            dec.prefill(
                &ids[from + at..from + at + k],
                (from + at) as u32,
                &pl(at, k),
                false,
            )
            .unwrap();
            at += k;
        }
        pos += n;
    }
    step(dec, &mut rec, pos, "step 4,096 tokens on");
    dec.restore(p1 as u32).unwrap();
    step(dec, &mut rec, p1, "step at the checkpoint");
    let n = rec.len();
    assert_eq!(
        rec[n - 1].1,
        rec[n - 3].1,
        "the step after the restore differs from the step taken there before"
    );
    pos = p1 + 1;
    for _ in 0..8 {
        step(dec, &mut rec, pos, "step after the restore");
        pos += 1;
    }
    dec.checkpoint(pos as u32, None).unwrap();
    let parked = dec.park(pos as u32, &vec![7; pos]).unwrap();
    {
        // another sequence in the same decoder
        let other = &ids[9000..14000];
        let orows = model::ple::rows_for_sequence(&w.cfg, other);
        let opl = |p: usize, n: usize| -> Vec<f32> {
            orows[p..p + n]
                .iter()
                .flat_map(|r| model::ple::embedding(w, r))
                .collect()
        };
        dec.reset().unwrap();
        prefill(dec, &other[..4999], &opl, false);
        dec.step(other[4999], 4999, &opl(4999, 1), &greedy).unwrap();
        rec.push((
            "other sequence, step 4999".into(),
            hash(&dec.logits().unwrap()),
        ));
    }
    dec.unpark(parked).unwrap();
    dec.restore(pos as u32).unwrap();
    step(dec, &mut rec, pos, "step after unpark");
    // TODO T5: parked a second time (handed over: onto the spare host blocks), the decoder goes on
    // inside the parked sequence from the checkpoint at `p1`, then the sequence comes back
    let at_p1 = rec
        .iter()
        .find(|r| r.0 == format!("step at the checkpoint {p1}"));
    let at_p1 = at_p1.unwrap().1;
    pos += 1;
    dec.checkpoint(pos as u32, None).unwrap();
    let parked = dec.park(pos as u32, &vec![7; pos]).unwrap();
    assert_eq!(
        parked.handed(),
        dec.kv_hot().is_some_and(|h| pos as u32 > h)
    );
    dec.restore_from(&parked, p1 as u32).unwrap();
    step(
        dec,
        &mut rec,
        p1,
        "step at the checkpoint of the parked sequence",
    );
    assert_eq!(
        rec.last().unwrap().1,
        at_p1,
        "the step inside the parked sequence differs from the step taken there before"
    );
    for q in p1 + 1..p1 + 9 {
        step(dec, &mut rec, q, "step inside the parked sequence");
    }
    dec.unpark(parked).unwrap();
    dec.restore(pos as u32).unwrap();
    step(dec, &mut rec, pos, "step after the second unpark");

    // ---- B: MTP cache
    dec.reset().unwrap();
    prefill(dec, &ids[..5120], &ples, true);
    for pos in 5120..5136 {
        dec.draft(ids[pos], pos as u32, 2).unwrap();
        for i in 0..2 {
            let o = dec.draft_out(i);
            rec.push((
                format!("draft {i} at {pos}: token {}", o.token),
                u64::from(o.margin.to_bits()),
            ));
        }
        step(dec, &mut rec, pos, "step between drafts");
    }
    rec
}

#[test]
#[ignore = "needs the GPU"]
fn tier_equals_plain() {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt("long");
    let ids: Vec<u32> = tok.encode(&text, true);
    assert!(ids.len() >= 14000, "prompt too short: {}", ids.len());
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    // TIER_Q8_ONLY=1: without the F16 half, whose plain decoder at 65536 does not fit beside a desktop
    // that holds more than ≈ 2 GiB of VRAM
    let q8_only = std::env::var("TIER_Q8_ONLY").is_ok_and(|v| v == "1");
    for (q8, rings) in [(true, &[4096u32, 8192][..]), (false, &[4096][..])] {
        if !q8 && q8_only {
            println!("tier: F16 cells skipped (TIER_Q8_ONLY)");
            continue;
        }
        let run = |hot: u32| {
            let t = std::time::Instant::now();
            let mut dec = Decoder::with_tier(
                &g,
                &dw,
                CTX,
                w.cfg.rms_eps,
                w.cfg.rope_freq_base as f32,
                false,
                q8,
                hot,
            )
            .unwrap();
            assert_eq!(dec.kv_hot(), (hot < CTX).then_some(hot));
            let rec = scenario(&mut dec, &w, &ids);
            dec.destroy();
            (rec, t.elapsed().as_secs_f64())
        };
        let (want, ts) = run(CTX);
        let cells = if q8 { "Q8_0" } else { "F16" };
        println!(
            "tier: {cells} cells, every cell on the card: {} rows, {ts:.1} s",
            want.len()
        );
        for &hot in rings {
            let (got, ts) = run(hot);
            assert_eq!(got.len(), want.len());
            for (a, b) in got.iter().zip(&want) {
                assert!(
                    a == b,
                    "{cells} cells, ring of {hot}: `{}` differs from the plain cache (`{}`)",
                    a.0,
                    b.0
                );
            }
            println!(
                "tier: {cells} cells, ring of {hot} cells = plain, bit for bit on {} rows, {ts:.1} s",
                got.len()
            );
        }
    }
    dw.free(&g);
}

/// TODO T3: at 262144 with the default ring, the plain kernels below the shallow limit (`attn_prep`,
/// `attn_sparse`, `pf_attn_q8` with `HOT` = 0, `attn_topk` over score arrays 65,536 blocks apart, a
/// score grid of 32,768 blocks) against the ring forms with the sliced top-k at every depth
/// (`KV_SHALLOW=0`): the same rows. The scenario stays below the limit, so nothing is cold in either.
#[test]
#[ignore = "needs the GPU"]
fn shallow_equals_ring() {
    const CTX: u32 = 262144;
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt("long");
    let ids: Vec<u32> = tok.encode(&text, true);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let hot = engine::attn::kv_hot(CTX, true);
    assert!(hot < CTX && engine::attn::shallow_limit(hot) > 20_000);
    let free0 = g.budget(gpu::Heap::Device).unwrap().free();
    let run = |shallow: bool| {
        // SAFETY: this test is the only thread of its process that reads or writes the environment.
        unsafe {
            if shallow {
                std::env::remove_var("KV_SHALLOW");
            } else {
                std::env::set_var("KV_SHALLOW", "0");
            }
        }
        settle(&g, free0);
        let t = std::time::Instant::now();
        let (eps, rope) = (w.cfg.rms_eps, w.cfg.rope_freq_base as f32);
        let mut dec = Decoder::with_tier(&g, &dw, CTX, eps, rope, false, true, hot).unwrap();
        let rec = scenario(&mut dec, &w, &ids);
        dec.destroy();
        (rec, t.elapsed().as_secs_f64())
    };
    let (want, ts) = run(false);
    println!(
        "shallow: ring forms at {CTX}, ring of {hot}: {} rows, {ts:.1} s",
        want.len()
    );
    let (got, ts) = run(true);
    assert_eq!(got.len(), want.len());
    for (a, b) in got.iter().zip(&want) {
        assert!(a == b, "`{}` differs from the ring forms (`{}`)", a.0, b.0);
    }
    println!(
        "shallow: plain forms = ring forms, bit for bit on {} rows, {ts:.1} s",
        got.len()
    );
    dw.free(&g);
}

/// TODO N6: `attn_score_win` (the default of decode windows above 131072) against `attn_score`
/// (`ATTN_SCORE_WIN=0`) where it is served: 262144 with the default ring and slots, long250k prefilled
/// to 200,000 tokens and then on to 247,808 (`N6_DEPTHS`), at each depth 16 windows of 2 / 3 / 4 / 3
/// columns (accepted) and a plain step. Every logit row must be the same with `ATTN_SCORE_WIN=0`, `=1`
/// and unset.
///
/// `PF_MAX_TOK=2048 cargo test -p engine --release --test tier score_win_at_depth -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn score_win_at_depth() {
    const CTX: u32 = 262144;
    let depths: Vec<usize> = std::env::var("N6_DEPTHS")
        .unwrap_or("200000,247808".into())
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt("long250k");
    let ids: Vec<u32> = tok.encode(&text, true);
    let last = *depths.last().unwrap();
    assert!(
        depths.is_sorted() && ids.len() > last + 64,
        "{} tokens",
        ids.len()
    );
    let rows = model::ple::rows_for_sequence(&w.cfg, &ids);
    let ples = |p: usize, n: usize| -> Vec<f32> {
        rows[p..p + n]
            .iter()
            .flat_map(|r| model::ple::embedding(&w, r))
            .collect()
    };
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let hot = engine::attn::kv_hot(CTX, true);
    let free0 = g.budget(gpu::Heap::Device).unwrap().free();
    let greedy = SampleParams::greedy();
    // `win`: `ATTN_SCORE_WIN` = 1 / 0; None = unset, the served default (`attn_score_win` beyond the
    // shallow limit, which the prefill crosses on its way to the first depth)
    let run = |win: Option<bool>| {
        // SAFETY: this test is the only thread of its process that reads or writes the environment.
        unsafe {
            match win {
                Some(win) => std::env::set_var("ATTN_SCORE_WIN", if win { "1" } else { "0" }),
                None => std::env::remove_var("ATTN_SCORE_WIN"),
            }
        }
        let want = match win {
            Some(win) => (win, false),
            None => (false, true),
        };
        assert_eq!(engine::attn::score_win(CTX), want);
        settle(&g, free0);
        let t = std::time::Instant::now();
        let (eps, rope) = (w.cfg.rms_eps, w.cfg.rope_freq_base as f32);
        let mut dec = Decoder::with_tier(&g, &dw, CTX, eps, rope, false, true, hot).unwrap();
        let mut rec: Vec<(String, u64)> = Vec::new();
        dec.reset().unwrap();
        let mut pos = 0usize;
        for &depth in &depths {
            assert!(pos <= depth);
            while pos < depth {
                let n = (depth - pos).min(pf_max() as usize);
                dec.prefill(&ids[pos..pos + n], pos as u32, &ples(pos, n), false)
                    .unwrap();
                pos += n;
            }
            for i in 0..16usize {
                let cols = [2, 3, 4, 3][i % 4];
                dec.window(
                    &ids[pos..pos + cols],
                    pos as u32,
                    &ples(pos, cols),
                    &vec![greedy; cols],
                )
                .unwrap();
                for c in 0..cols {
                    rec.push((
                        format!("window of {cols} at {pos}, column {c}"),
                        hash(&dec.window_logits(c as u32).unwrap()),
                    ));
                }
                dec.accept(cols as u32);
                pos += cols;
            }
            dec.step(ids[pos], pos as u32, &ples(pos, 1), &greedy)
                .unwrap();
            rec.push((format!("step at {pos}"), hash(&dec.logits().unwrap())));
            pos += 1;
        }
        dec.destroy();
        (rec, t.elapsed().as_secs_f64())
    };
    assert!(engine::attn::shallow_limit(hot) < depths[0] as u32);
    let (want, ts) = run(Some(false));
    println!(
        "score_win: attn_score at {CTX}, ring of {hot}, depths {depths:?}: {} rows, {ts:.1} s",
        want.len()
    );
    let distinct: std::collections::HashSet<u64> = want.iter().map(|r| r.1).collect();
    assert!(distinct.len() > want.len() / 2, "the rows repeat");
    for (what, win) in [("attn_score_win", Some(true)), ("the default", None)] {
        let (got, ts) = run(win);
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(&want) {
            assert!(
                a == b,
                "{what}: `{}` differs from attn_score (`{}`)",
                a.0,
                b.0
            );
        }
        println!(
            "score_win: {what} = attn_score, bit for bit on {} rows, {ts:.1} s",
            got.len()
        );
    }
    dw.free(&g);
}

/// TODO T3: the slot cache against the plain cache, bit for bit, with blocks losing their slots and
/// with a cut back that empties the maps. Run with `KV_SLOTS=2048` (the fewest a cache may have); the
/// tiered decoder has a ring of 4,096 cells at 65536 (Q8_0).
///
/// Prefill of 3,000 tokens, a checkpoint, prefill to 16,000 (4,000 blocks, all but the last ≈ 500
/// cold); 160 steps and 40 windows of 4 columns, each of which gives slots to the cold blocks it
/// selects — more than 2,048 over the run, so blocks lose their slots and get them again (asserted
/// through `Decoder::slot_hands`); then a restore of the checkpoint at 3,000, far below the cells
/// that have slots, and another text from there: 9,000 tokens of prefill and 60 steps, whose blocks
/// reuse the numbers of blocks that had slots.
/// `KV_SLOTS=2048 cargo test -p engine --release --test tier slots_equal_plain -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn slots_equal_plain() {
    const HOT: u32 = 4096;
    let slots = engine::attn::kv_slots(CTX, HOT);
    assert_eq!(slots, 2048, "run with KV_SLOTS=2048");
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt("long");
    let ids: Vec<u32> = tok.encode(&text, true);
    assert!(ids.len() >= 16400, "prompt too short: {}", ids.len());
    // the second text: the first 3,000 tokens, then another part of the prompt
    let ids2: Vec<u32> = ids[..3000]
        .iter()
        .chain(&ids[5000..14100])
        .copied()
        .collect();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let greedy = SampleParams::greedy();
    let free0 = g.budget(gpu::Heap::Device).unwrap().free();
    let run = |hot: u32| {
        settle(&g, free0);
        let t = std::time::Instant::now();
        let (eps, rope) = (w.cfg.rms_eps, w.cfg.rope_freq_base as f32);
        let mut dec = Decoder::with_tier(&g, &dw, CTX, eps, rope, false, true, hot).unwrap();
        // A sparse trial must match the original plain pipeline, even when ATTN_GRID is set.
        #[cfg(feature = "kernel-tuning")]
        if hot == CTX && std::env::var("ATTN_GRID").is_ok_and(|v| v.starts_with('s')) {
            dec.set_attention_grid("base").unwrap();
        }
        let mut rec: Vec<(String, u64)> = Vec::new();
        let feed = |dec: &mut Decoder, seq: &[u32], from: usize, to: usize| {
            let rows = model::ple::rows_for_sequence(&w.cfg, &seq[..to]);
            let mut pos = from;
            while pos < to {
                let n = (to - pos).min(pf_max() as usize);
                let pl: Vec<f32> = rows[pos..pos + n]
                    .iter()
                    .flat_map(|r| model::ple::embedding(&w, r))
                    .collect();
                dec.prefill(&seq[pos..pos + n], pos as u32, &pl, false)
                    .unwrap();
                pos += n;
            }
        };
        let ple1 = |seq: &[u32], p: usize| {
            let prev = |k: usize| p.checked_sub(k).map(|i| seq[i]);
            model::ple::embedding(&w, &model::ple::rows(&w.cfg, seq[p], [prev(1), prev(2)]))
        };
        dec.reset().unwrap();
        feed(&mut dec, &ids, 0, 3000);
        dec.checkpoint(3000, None).unwrap();
        feed(&mut dec, &ids, 3000, 16000);
        let mut pos = 16000;
        for _ in 0..160 {
            dec.step(ids[pos], pos as u32, &ple1(&ids, pos), &greedy)
                .unwrap();
            rec.push((format!("step {pos}"), hash(&dec.logits().unwrap())));
            pos += 1;
        }
        for i in 0..40 {
            let pl: Vec<f32> = (0..4).flat_map(|c| ple1(&ids, pos + c)).collect();
            dec.window(&ids[pos..pos + 4], pos as u32, &pl, &[greedy; 4])
                .unwrap();
            for c in 0..4 {
                rec.push((
                    format!("window {i} column {c} at {}", pos + c),
                    hash(&dec.window_logits(c as u32).unwrap()),
                ));
            }
            dec.accept(4);
            pos += 4;
        }
        let hands = dec.slot_hands().unwrap();
        dec.restore(3000).unwrap();
        feed(&mut dec, &ids2, 3000, 12000);
        for pos in 12000..12060 {
            dec.step(ids2[pos], pos as u32, &ple1(&ids2, pos), &greedy)
                .unwrap();
            rec.push((
                format!("second text, step {pos}"),
                hash(&dec.logits().unwrap()),
            ));
        }
        let hands2 = dec.slot_hands().unwrap();
        dec.destroy();
        (rec, hands, hands2, t.elapsed().as_secs_f64())
    };
    let (want, h, _, ts) = run(CTX);
    assert!(h.is_empty(), "a plain cache has no slots");
    println!(
        "slots: every cell on the card: {} rows, {ts:.1} s",
        want.len()
    );
    let (got, hands, hands2, ts) = run(HOT);
    println!(
        "slots: ring of {HOT} cells, {slots} slots per cache: slots given out per trunk cache {:?} on the \
         first text, {:?} on the second (after the cut back); {ts:.1} s",
        &hands[..10],
        &hands2[..10]
    );
    assert_eq!(got.len(), want.len());
    for (a, b) in got.iter().zip(&want) {
        assert!(a == b, "`{}` differs from the plain cache (`{}`)", a.0, b.0);
    }
    assert!(
        hands[..10].iter().all(|&n| n > slots),
        "no trunk cache gave out more slots than it has: nothing lost its slot"
    );
    assert!(
        hands2[..10]
            .iter()
            .zip(&hands[..10])
            .all(|(b, a)| b < a && *b > 0),
        "the cut back did not empty the maps"
    );
    println!(
        "slots: = plain, bit for bit on {} rows, with blocks losing their slots and a cut back below them",
        got.len()
    );
    dw.free(&g);
}

/// TODO T5: sessions with sequences longer than the ring (4,096 cells at 65536, Q8_0), which are
/// parked by handing the host blocks over. Every request must give exactly what a fresh run over its
/// whole prompt gives (first logits bit for bit, tokens, drafts; prompts through quiet windows, as in
/// `spec`'s `slots`), must park / unpark as the comment says, and the engine must never hold more
/// than two sets of host blocks.
///   A1  conversation A (≈ 4,600 tokens) → 48 tokens
///   B1  conversation B (≈ 4,400 tokens, nothing shared) → A is handed over, B starts on new blocks
///   A2  A1's sequence + more → B is handed over and takes A's place on the shelf, A's blocks come
///       back without a third set (`Decoder::park_for`) and A resumes at its end
///   S1  a short conversation → A is handed over (B, the older handed-over sequence, leaves the shelf
///       and its blocks are the ones S runs on)
///   A3  A2's sequence + more → A comes back at its end; the decoder's blocks become the spare ones
///   E1  the first 3,000 tokens of A + another text → A is handed over onto the spare blocks and E
///       starts at A's checkpoint before 3,000 (the prefix's cells are copied host → host)
///   A4  A3's sequence + more → E is handed over, A comes back
///
/// `cargo test -p engine --release --test tier handed_sessions -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn handed_sessions() {
    const HOT: u32 = 4096;
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let tpl = template::ChatTemplate::from_gguf(&w.model).unwrap();
    let file = |f: &str| gguf::locate::prompt(f);
    let one = |s: &str| tok.encode(s, true)[0];
    let eog = [one("<|im_end|>"), one("<|endoftext|>")];
    let chat = |user: &str| {
        let msgs = serde_json::json!([{"role": "user", "content": user}]);
        tok.encode(
            &tpl.render(&template::normalize_messages(&msgs), None, None, true)
                .unwrap(),
            true,
        )
    };
    let more = |text: &str| {
        tok.encode(
            &format!(
                "<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n"
            ),
            true,
        )
    };
    let long = file("long.txt");
    let part = |from: usize, n: usize| -> String { long.chars().skip(from).take(n).collect() };
    let pa = chat(&part(0, 17_000));
    let pb = chat(&part(17_000, 18_500));
    let ps = chat(&file("reason.txt"));
    let tail = tok.encode(&part(35_500, 9_000), false);
    assert!(
        pa.len() > HOT as usize + 200 && pb.len() > HOT as usize + 200 && tail.len() > 1500,
        "A {} / B {} / tail {} tokens",
        pa.len(),
        pb.len(),
        tail.len()
    );
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let (eps, rope) = (w.cfg.rms_eps, w.cfg.rope_freq_base as f32);
    let mut dec = Decoder::with_tier(&g, &dw, CTX, eps, rope, false, true, HOT).unwrap();
    let set = engine::attn::AttnCache::host_bytes(CTX, true) * 11;
    let go = |dec: &mut Decoder, sess: &mut Session, ids: &[u32], n: usize, on: bool| {
        generate_in(
            &w,
            dec,
            sess,
            ids,
            None,
            Config {
                n,
                depth: Depth::fixed(1),
                suffix: None,
                images: &[],
                params: SampleParams::greedy(),
                eog: &eog,
                tamper: None,
                first_logits: true,
                prompt_window: on,
                prefill: false,
                ckpt_every: if on { 512 } else { 0 },
                ckpt_gen: if on { 32 } else { 0 },
                park: if on { 2 } else { 0 },
                on_tokens: None,
                cancel: None,
                round_log: false,
            },
        )
        .unwrap()
    };
    let mut sess = Session::default();
    // (name, prompt, result, parked / unparked, reused at least, reused at most)
    type Row = (
        &'static str,
        Vec<u32>,
        Generated,
        (bool, bool),
        usize,
        usize,
    );
    let mut rows: Vec<Row> = Vec::new();
    let mut run = |dec: &mut Decoder,
                   sess: &mut Session,
                   name: &'static str,
                   ids: Vec<u32>,
                   swap: (bool, bool),
                   reused: (usize, usize)| {
        let r = go(dec, sess, &ids, 48, true);
        // host blocks: the decoder's, and one more set at most (parked or spare)
        let sets = set + sess.parked_host_bytes() + dec.host_spare_bytes();
        assert!(
            sets <= 2 * set,
            "{name}: {} sets of host blocks",
            sets / set
        );
        println!(
            "{name}: {} prompt tokens, reused {}, parked {} / unparked {} ({:.1} ms); host blocks parked \
             {:.0} MiB, spare {:.0} MiB, other parked bytes {:.0} MiB",
            ids.len(),
            r.stats.reused,
            r.stats.parked,
            r.stats.unparked,
            1e3 * r.stats.swap_s,
            sess.parked_host_bytes() as f64 / (1 << 20) as f64,
            dec.host_spare_bytes() as f64 / (1 << 20) as f64,
            sess.parked_bytes() as f64 / (1 << 20) as f64
        );
        let seq: Vec<u32> = ids.iter().chain(&r.tokens).copied().collect();
        rows.push((name, ids, r, swap, reused.0, reused.1));
        seq
    };
    let then =
        |seq: &[u32], text: &str| -> Vec<u32> { seq.iter().copied().chain(more(text)).collect() };
    let a1 = run(
        &mut dec,
        &mut sess,
        "A1",
        pa.clone(),
        (false, false),
        (0, 0),
    );
    run(
        &mut dec,
        &mut sess,
        "B1",
        pb.clone(),
        (true, false),
        (0, 64),
    );
    let p = then(&a1, "Summarise that in one sentence.");
    let a2 = run(
        &mut dec,
        &mut sess,
        "A2",
        p,
        (true, true),
        (a1.len() - 1, a1.len() - 1),
    );
    run(
        &mut dec,
        &mut sess,
        "S1",
        ps.clone(),
        (true, false),
        (0, 64),
    );
    let p = then(&a2, "Shorter.");
    let live = ps.len() + 48 >= 1024;
    let a3 = run(
        &mut dec,
        &mut sess,
        "A3",
        p,
        (live, true),
        (a2.len() - 1, a2.len() - 1),
    );
    let mut pe = pa[..3000].to_vec();
    pe.push((pa[3000] + 1) % N_VOCAB);
    pe.extend(&tail[..1500]);
    pe.extend(more("Ignore the text above. Name three prime numbers."));
    assert!(pe.len() > HOT as usize + 200);
    run(&mut dec, &mut sess, "E1", pe, (true, false), (2048, 3000));
    let p = then(&a3, "And in German.");
    run(
        &mut dec,
        &mut sess,
        "A4",
        p,
        (true, true),
        (a3.len() - 1, a3.len() - 1),
    );
    sess.destroy(&mut dec);
    let mut bad = 0;
    for (name, ids, r, swap, lo, hi) in &rows {
        let f = go(
            &mut dec,
            &mut Session::default(),
            ids,
            r.tokens.len(),
            false,
        );
        let (lr, lf) = (
            r.first_logits.as_ref().unwrap(),
            f.first_logits.as_ref().unwrap(),
        );
        let dl = (lr.iter().zip(lf))
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let s = &r.stats;
        let ok = dl == 0
            && r.tokens == f.tokens
            && r.drafts == f.drafts
            && (s.parked, s.unparked) == *swap
            && (*lo..=*hi).contains(&s.reused);
        println!(
            "  {name}: logits differing {dl}, tokens {}, drafts {}, parked / unparked {:?} (want {swap:?}), \
             reused {} (want {lo} … {hi}) → {}",
            if r.tokens == f.tokens {
                "equal"
            } else {
                "DIFFER"
            },
            if r.drafts == f.drafts {
                "equal"
            } else {
                "DIFFER"
            },
            (s.parked, s.unparked),
            s.reused,
            if ok { "ok" } else { "FAILED" }
        );
        bad += !ok as usize;
    }
    dec.destroy();
    dw.free(&g);
    assert_eq!(bad, 0, "{bad} requests differ from their fresh runs");
}

/// TODO T5 at depth: what parking costs when the sequence is far longer than the ring. 262144 with
/// the default ring; long250k prefilled to `T5_DEPTH` tokens (default 200,000), a checkpoint and a
/// step there; then twice: park (the first time onto new host blocks, the second onto the spare
/// ones), another sequence of 2,000 tokens from an empty decoder (what a side query does), unpark,
/// restore and the step again — the same logits bit for bit, after the ring was refilled from host
/// memory. Prints the wall time of each part.
///
/// `PF_MAX_TOK=512 cargo test -p engine --release --test tier handed_depth -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn handed_depth() {
    const CTX: u32 = 262144;
    let depth: usize = std::env::var("T5_DEPTH").map_or(200_000, |v| v.parse().unwrap());
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt("long250k");
    let ids: Vec<u32> = tok.encode(&text, true);
    assert!(ids.len() > depth + 1, "prompt too short: {}", ids.len());
    let other: Vec<u32> = ids[ids.len() - 2001..].to_vec();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let hot = engine::attn::kv_hot(CTX, true);
    assert!((hot as usize) < depth, "ring of {hot} cells");
    let (eps, rope) = (w.cfg.rms_eps, w.cfg.rope_freq_base as f32);
    let mut dec = Decoder::with_tier(&g, &dw, CTX, eps, rope, false, true, hot).unwrap();
    let greedy = SampleParams::greedy();
    let feed = |dec: &mut Decoder, seq: &[u32], to: usize| {
        let rows = model::ple::rows_for_sequence(&w.cfg, &seq[..to]);
        let mut pos = 0;
        while pos < to {
            let n = (to - pos).min(pf_max() as usize);
            let pl: Vec<f32> = rows[pos..pos + n]
                .iter()
                .flat_map(|r| model::ple::embedding(&w, r))
                .collect();
            dec.prefill(&seq[pos..pos + n], pos as u32, &pl, false)
                .unwrap();
            pos += n;
        }
    };
    let step = |dec: &mut Decoder, seq: &[u32], p: usize| {
        let prev = |k: usize| p.checked_sub(k).map(|i| seq[i]);
        let pl = model::ple::embedding(&w, &model::ple::rows(&w.cfg, seq[p], [prev(1), prev(2)]));
        dec.step(seq[p], p as u32, &pl, &greedy).unwrap();
        hash(&dec.logits().unwrap())
    };
    let ms = |t: std::time::Instant| 1e3 * t.elapsed().as_secs_f64();
    let host = || g.held(gpu::Heap::Host).bytes >> 20;
    dec.reset().unwrap();
    let t = std::time::Instant::now();
    feed(&mut dec, &ids, depth);
    println!(
        "handed: ring of {hot} cells at {CTX}; prefill to {depth} in {:.1} s; host memory held {} MiB",
        t.elapsed().as_secs_f64(),
        host()
    );
    dec.checkpoint(depth as u32, None).unwrap();
    let want = step(&mut dec, &ids, depth);
    let t = std::time::Instant::now();
    let again = {
        dec.restore(depth as u32).unwrap();
        step(&mut dec, &ids, depth)
    };
    println!("handed: restore + step in place {:.1} ms", ms(t));
    assert_eq!(again, want);
    for round in ["new host blocks", "the spare host blocks"] {
        let t = std::time::Instant::now();
        let parked = dec.park(depth as u32, &vec![7; depth as usize]).unwrap();
        let t_park = ms(t);
        assert!(parked.handed());
        let held = (parked.bytes() >> 20, parked.host_bytes() >> 20, host());
        let t = std::time::Instant::now();
        dec.reset().unwrap();
        feed(&mut dec, &other, 2000);
        step(&mut dec, &other, 2000);
        let t_other = ms(t);
        let t = std::time::Instant::now();
        dec.unpark(parked).unwrap();
        dec.restore(depth as u32).unwrap();
        let t_unpark = ms(t);
        let t = std::time::Instant::now();
        let got = step(&mut dec, &ids, depth);
        let t_step = ms(t);
        println!(
            "handed: park onto {round} {t_park:.1} ms (parked {} MiB + {} MiB of host blocks, host memory \
             held {} MiB); the other sequence {t_other:.0} ms; unpark + restore {t_unpark:.1} ms; first step \
             (ring refill) {t_step:.1} ms; spare {} MiB",
            held.0,
            held.1,
            held.2,
            dec.host_spare_bytes() >> 20
        );
        assert_eq!(got, want, "the step after the unpark differs");
    }
    let t = std::time::Instant::now();
    let got = step(&mut dec, &ids, depth + 1);
    println!("handed: a step after that {:.1} ms ({got:016x})", ms(t));
    dec.destroy();
    dw.free(&g);
}
