//! Profile of one verify round at populated depth (TODO B8).
//!
//!   cargo run -p engine --release --example round_profile -- [--depths 1000,20000,64000] [--rounds 48]
//!       [--reps 24] [--prompt long80k] [--ctx 131072] [--out bench/results/B8-<stamp>/profile.jsonl]
//!
//! `--prompt` names a file of `bench/workloads/`; `--ctx 262144` profiles the
//! tiered cache (TODO T3).
//!
//! TODO DC1: `--widths 2,3,4` (window columns, default 2,3); `--warmup N` rounds per width before the
//! measured ones (default 4; ≥ 150 when deep, so the slot cache is filled); `--first N`: the first N
//! rounds after each depth's prefill at `--first-width` columns (default 3), each with its GPU span —
//! what a short agent reply sees, before the slots hold anything; `--upward`: no reset between depths
//! (the default resets and prefills each depth from 0): after a depth's rounds one quiet step, then
//! prefill from there to the next depth; `--reps 0` skips the ablation.
//!
//! Serving setup: 131072 context, Q8_0 K/V, draft shortlist 40,960 + ring 8,192. For each depth the
//! prompt's first D tokens go through prefill (with MTP cells); then, at widths 2 and 3 columns
//! (depth 1 and 2), rounds of draft + verify window on the prompt's own next tokens (teacher-forced:
//! every column is accepted, so the depth moves by at most rounds × 3 tokens per pass):
//!
//! 0. (`--first N`) the cold rounds above; then `--warmup` rounds per width;
//! 1. untimed: wall of the PLE gather, the draft call, the window call and the whole round;
//! 2. GPU span (timestamps around each submission): GPU time of draft and window; host = wall − GPU
//!    of the same rounds;
//! 3. per-dispatch timestamps: GPU µs and dispatches per kernel label (overstates small kernels);
//! 4. expert log: distinct routed experts per layer → bytes the window reads;
//! 5. ablation (accept(0), nothing advances): window span with each kernel family left out
//!    ([`Decoder::set_skip`]), all families in turn on each of `reps` earlier positions; family cost =
//!    full − without it. "all" = every family out.
//!
//! Bytes per round = dense weights read once per window (everything on the card but the routed experts,
//! the MTP block and the token embedding) + distinct experts × their bytes + per draft the MTP block's
//! dense part, 8 of its experts and the shortlist rows of the head. K/V and recurrent state bytes are
//! not counted (attention's share shows in the ablation).

use engine::decode::{Decoder, is_attn};
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use serde_json::{Value, json};
use std::time::Instant;

const SHORTLIST: usize = 40960;
const RING: u32 = 8192;
const FAMILIES: [&str; 9] = [
    "mixers", "gdn", "attn", "ple", "routed", "shared", "head", "sampler", "all",
];

fn arg(a: &[String], k: &str, d: &str) -> String {
    a.iter()
        .position(|x| x == k)
        .map_or(d.to_string(), |i| a[i + 1].clone())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    benchrun::quantile(&v, 0.5)
}

/// Weight class of a device tensor, by name. In the GDN layers (not [`is_attn`]) `attn_qkv_gate` is the
/// GDN input projection; the mixers' `hc_attn` tensors are mixers.
fn class(name: &str) -> &'static str {
    let layer = name
        .strip_prefix("blk.")
        .and_then(|r| r.split('.').next())
        .and_then(|n| n.parse::<usize>().ok());
    if layer == Some(40) {
        if name.contains("_exps") {
            "mtp experts"
        } else {
            "mtp dense"
        }
    } else if name.contains("hc_") {
        "mixers"
    } else if name.contains("_exps") {
        "routed experts"
    } else if name.contains("_shexp") {
        "shared expert"
    } else if name.contains("ffn_gate_inp") {
        "router"
    } else if name.contains("ssm_") || (name.contains("attn_") && !layer.is_some_and(is_attn)) {
        "GDN"
    } else if name.contains("attn_") || name.contains("indexer.") {
        "attention"
    } else if name.contains("ple_") {
        "PLE"
    } else if name.starts_with("token_embd") {
        "token embedding"
    } else if name.starts_with("output.") {
        "LM head"
    } else {
        "other"
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let depths: Vec<usize> = arg(&a, "--depths", "1000,20000,64000")
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let rounds: usize = arg(&a, "--rounds", "48").parse().unwrap();
    let reps: usize = arg(&a, "--reps", "24").parse().unwrap();
    let prompt = arg(&a, "--prompt", "long80k");
    let ctx: u32 = arg(&a, "--ctx", "131072").parse().unwrap();
    let widths: Vec<usize> = arg(&a, "--widths", "2,3")
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    assert!(
        widths
            .iter()
            .all(|w| (2..=engine::decode::MAX_COLS).contains(w))
    );
    let warmup: usize = arg(&a, "--warmup", "4").parse().unwrap();
    let first: usize = arg(&a, "--first", "0").parse().unwrap();
    let first_width: usize = arg(&a, "--first-width", "3").parse().unwrap();
    assert!((2..=engine::decode::MAX_COLS).contains(&first_width));
    let upward = a.iter().any(|x| x == "--upward");
    assert!(
        !upward || depths.windows(2).all(|d| d[0] < d[1]),
        "--upward needs rising depths"
    );
    // the ablation's windows run behind the position and are not accepted: the tiered cache would take
    // the next window ahead of them for a sequence it does not hold and refill the ring from host memory
    assert!(!upward || reps == 0, "--upward needs --reps 0");
    // tokens one depth consumes: the cold rounds, per width every round of parts 0–4, the quiet step
    let per_depth = first * first_width
        + widths
            .iter()
            .map(|w| (warmup + 2 * rounds + 26) * w)
            .sum::<usize>()
        + 1;
    if upward {
        for d in depths.windows(2) {
            assert!(
                d[0] + per_depth <= d[1],
                "depth {} after {}: {per_depth} tokens apart at least",
                d[1],
                d[0]
            );
        }
    }
    let out = arg(
        &a,
        "--out",
        &format!("bench/results/B8-{}/profile.jsonl", benchrun::stamp()),
    );
    let model_path = benchrun::default_model();
    let w = model::Weights::open(&model_path).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt(&prompt);
    let ids = tok.encode(&text, true);
    let need = depths.iter().max().unwrap() + per_depth + 8;
    assert!(
        ids.len() >= need,
        "{prompt}: {} tokens, need {need}",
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
    // XT3/XT58: sizing from the shared budgeting module so the pool sizes like serving's.
    // `hot` follows serving: the KV_HOT env default, else a 65536 ring above 65536 and ctx below it.
    let kv_q8 = true;
    let hot = if std::env::var_os("KV_HOT").is_some() {
        engine::attn::kv_hot(ctx, kv_q8)
    } else if ctx > 65536 {
        65536
    } else {
        ctx
    };
    // XT58: the shared budgeting module replaces the hand-mirrored formula (XT3).
    let dyn_reserve = engine::budget::Budgets::compute(
        ctx,
        hot,
        kv_q8,
        Decoder::prefill_plan_bytes(ctx),
        1, // single-seat profile (Decoder::with_tier)
        engine::budget::moe_target_mib(),
    )
    .total();
    let (dw, _) = load(&g, &w.model, dyn_reserve).unwrap();
    let mut dec = Decoder::with_tier(
        &g,
        &dw,
        ctx,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        kv_q8,
        hot,
    )
    .unwrap();
    let sp = tok.special_ids();
    dec.set_shortlist(&engine::spec::draft_vocab(&sp, SHORTLIST - sp.len()), RING)
        .unwrap();
    dec.set_skip("").unwrap();
    let level = std::fs::read_to_string(
        benchrun::card()
            .unwrap()
            .join("power_dpm_force_performance_level"),
    )
    .unwrap_or_default()
    .trim()
    .to_string();

    // weight bytes by class
    let mut by_class: Vec<(&str, u64)> = Vec::new();
    for t in &dw.tensors {
        let c = class(&t.name);
        match by_class.iter_mut().find(|e| e.0 == c) {
            Some(e) => e.1 += t.bytes,
            None => by_class.push((c, t.bytes)),
        }
    }
    by_class.sort_by_key(|e| std::cmp::Reverse(e.1));
    let cb = |c: &str| by_class.iter().find(|e| e.0 == c).map_or(0, |e| e.1);
    let dense_window: u64 = by_class
        .iter()
        .filter(|e| {
            !matches!(
                e.0,
                "routed experts" | "mtp dense" | "mtp experts" | "token embedding"
            )
        })
        .map(|e| e.1)
        .sum();
    let draft_bytes = cb("mtp dense")
        + cb("mtp experts") * 8 / 256
        + cb("LM head") * (SHORTLIST as u64 + RING as u64) / 248_320;
    let expert_bytes = dec.expert_bytes();
    println!(
        "# B8 round profile | power level {level} | ctx {ctx} Q8_0 | shortlist {SHORTLIST} + {RING}"
    );
    println!("weight bytes by class (GB):");
    for (c, b) in &by_class {
        println!("  {c:<16} {:7.3}", *b as f64 / 1e9);
    }
    println!(
        "dense read once per window {:.3} GB; per draft step {:.3} GB",
        dense_window as f64 / 1e9,
        draft_bytes as f64 / 1e9
    );

    let mut jl = benchrun::Jsonl::create(
        &out,
        &model_path,
        json!({
            "runner": "examples/round_profile", "ctx": ctx, "kv": "q8_0", "prompt": prompt,
            "prompt_tokens": ids.len(), "depths": depths, "rounds": rounds, "reps": reps,
            "widths": widths, "warmup": warmup, "first": first, "first_width": first_width,
            "upward": upward, "kv_hot": dec.kv_hot(),
            "env": (["KV_HOT", "KV_SLOTS", "KV_SHALLOW", "ATTN_SCORE_WIN", "PF_F16", "PF_MAX_TOK"]
                .map(|k| (k, std::env::var(k).ok()))),
            "shortlist": SHORTLIST, "ring": RING, "level": level,
            "bytes_by_class": by_class.iter().map(|(c, b)| json!([c, b])).collect::<Vec<_>>(),
            "dense_window_bytes": dense_window, "draft_bytes": draft_bytes,
        }),
    )
    .unwrap();

    let mut pos = 0usize;
    for (di, &depth) in depths.iter().enumerate() {
        dec.set_span(false).unwrap();
        dec.set_timed(false).unwrap();
        dec.set_skip("").unwrap();
        if !upward || di == 0 {
            dec.reset().unwrap();
            pos = 0;
        }
        let tp = Instant::now();
        let from = pos;
        while pos < depth {
            let n = (depth - pos).min(engine::decode::pf_max() as usize);
            dec.prefill(&ids[pos..pos + n], pos as u32, &ples(pos, n), true)
                .unwrap();
            pos += n;
        }
        let prefill_s = tp.elapsed().as_secs_f64();
        println!("\n## depth {depth}: prefill {from} → {depth} in {prefill_s:.1} s");
        let greedy = SampleParams::greedy();
        // one round at `pos`: draft cols - 1, verify cols, accept all
        let round = |dec: &mut Decoder, pos: &mut usize, cols: usize| {
            let t0 = Instant::now();
            let pl = ples(*pos, cols);
            let t1 = Instant::now();
            let (_, td) = dec.draft(ids[*pos], *pos as u32, cols - 1).unwrap();
            let t2 = Instant::now();
            let (_, tw) = dec
                .window(
                    &ids[*pos..*pos + cols],
                    *pos as u32,
                    &pl,
                    &vec![greedy; cols],
                )
                .unwrap();
            let t3 = Instant::now();
            dec.accept(cols as u32);
            *pos += cols;
            let s = |a: Instant, b: Instant| 1e6 * (b - a).as_secs_f64();
            ([s(t0, t1), s(t1, t2), s(t2, t3), s(t0, t3)], td, tw)
        };
        // 0. the first rounds after the prefill, each with its GPU span (the first one also records the
        // commands: its wall is not comparable, its GPU span is)
        if first > 0 {
            dec.set_span(true).unwrap();
            let mut cold = Vec::new();
            for _ in 0..first {
                let at = pos;
                let (t, td, tw) = round(&mut dec, &mut pos, first_width);
                let (td, tw) = (td.unwrap().total_us, tw.unwrap().total_us);
                cold.push((at, t[3], td, tw));
            }
            dec.set_span(false).unwrap();
            let med = |r: std::ops::Range<usize>, f: fn(&(usize, f64, f64, f64)) -> f64| {
                median(
                    cold[r.start.min(first)..r.end.min(first)]
                        .iter()
                        .map(f)
                        .collect(),
                )
            };
            println!(
                "first {first} rounds after the prefill, {first_width} columns (median window GPU µs / round wall µs):"
            );
            for r in [0..1, 1..8, 8..16, 16..32, 32..64, 64..usize::MAX] {
                if r.start < first {
                    println!(
                        "  rounds {:>3} … {:<3} window {:7.0}  draft {:5.0}  round wall {:7.0}",
                        r.start + 1,
                        r.end.min(first),
                        med(r.clone(), |c| c.3),
                        med(r.clone(), |c| c.2),
                        med(r, |c| c.1)
                    );
                }
            }
            jl.row(json!({
                "kind": "first", "depth": depth, "cols": first_width,
                "prefill_from": from, "prefill_s": prefill_s,
                "rounds": cold.iter().map(|c| json!({"pos": c.0, "round_us": c.1,
                    "draft_gpu_us": c.2, "window_gpu_us": c.3})).collect::<Vec<_>>(),
            }))
            .unwrap();
        }
        let mut measured = Vec::new();
        for &cols in &widths {
            // warm-up (records the commands; when deep, also fills the slot cache)
            for _ in 0..warmup {
                round(&mut dec, &mut pos, cols);
            }
            // 1. untimed wall — phase timers ON: attributes the first-touch cold excess
            dec.set_phases(true);
            let mut wall: [Vec<f64>; 4] = Default::default();
            for _ in 0..rounds {
                let (t, _, _) = round(&mut dec, &mut pos, cols);
                for i in 0..4 {
                    wall[i].push(t[i]);
                }
            }
            let wall = wall.map(median);
            let (c_tier, c_ensure, c_runs) = dec.phase_us();
            println!(
                "  first-pass phases per round: tier {:.0} + ensure {:.0} ({} calls) + runs {:.0} ({} calls)",
                c_tier.iter().sum::<f64>() / rounds as f64,
                c_ensure.iter().sum::<f64>() / rounds as f64,
                c_ensure.len(),
                c_runs.iter().sum::<f64>() / rounds as f64,
                c_runs.len(),
            );
            dec.set_phases(false);
            // 2. GPU spans
            dec.set_span(true).unwrap();
            round(&mut dec, &mut pos, cols);
            let (mut gd, mut gw, mut host) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..rounds {
                let (t, td, tw) = round(&mut dec, &mut pos, cols);
                let (td, tw) = (td.unwrap().total_us, tw.unwrap().total_us);
                gd.push(td);
                gw.push(tw);
                // host time of the same round (the spans add ≈ 50 µs of wait, TODO B4)
                host.push(t[3] - td - tw);
            }
            let (gd, gw, host) = (median(gd), median(gw), median(host));
            let (nd, nb) = dec.window_launches(cols).unwrap();
            dec.set_span(false).unwrap();
            // 3. per-dispatch timestamps
            dec.set_timed(true).unwrap();
            round(&mut dec, &mut pos, cols);
            let mut labels: Vec<(String, f64, usize)> = Vec::new();
            let n_timed = 8;
            for _ in 0..n_timed {
                let (_, td, tw) = round(&mut dec, &mut pos, cols);
                for (part, t) in [("draft", td.unwrap()), ("window", tw.unwrap())] {
                    for (l, us, n) in t.by_label() {
                        let key = format!("{part}:{l}");
                        match labels.iter_mut().find(|e| e.0 == key) {
                            Some(e) => e.1 += us / n_timed as f64,
                            None => labels.push((key, us / n_timed as f64, n)),
                        }
                    }
                }
            }
            labels.sort_by(|a, b| b.1.total_cmp(&a.1));
            dec.set_timed(false).unwrap();
            // 3b. host-side phases of the window call: tier_before, expert ensure, chunk runs
            dec.set_phases(true);
            let mut ph_wall = Vec::new();
            for _ in 0..24 {
                ph_wall.push(round(&mut dec, &mut pos, cols).0[2]);
            }
            let (tier, ensure, runs) = dec.phase_us();
            let m_wall = median(ph_wall);
            let m_tier = tier.iter().sum::<f64>() / 24.0;
            let m_ens = ensure.iter().sum::<f64>() / 24.0;
            let m_run = runs.iter().sum::<f64>() / 24.0;
            println!(
                "  host phases per round: window call {:.0} µs = tier {:.0} + ensure {:.0} ({} calls) + runs {:.0} ({} calls) + rest {:.0}",
                m_wall,
                m_tier,
                m_ens,
                ensure.len(),
                m_run,
                runs.len(),
                m_wall - m_tier - m_ens - m_run,
            );
            dec.set_phases(false);
            // 3c. untimed wall again after the timed passes: first-touch test for the pass gap
            let mut wall2: [Vec<f64>; 4] = Default::default();
            for _ in 0..rounds {
                let (t, _, _) = round(&mut dec, &mut pos, cols);
                for i in 0..4 {
                    wall2[i].push(t[i]);
                }
            }
            let wall2 = wall2.map(median);
            println!(
                "  untimed repeat: round {:.0} µs, window call {:.0} (first pass: {:.0}, {:.0})",
                wall2[3], wall2[2], wall[3], wall[2],
            );
            // 4. distinct experts
            dec.set_expert_log(1).unwrap();
            let mut distinct = [0f64; 40];
            let n_log = 16;
            for _ in 0..n_log {
                round(&mut dec, &mut pos, cols);
                let d = dec.take_expert_ids().unwrap().distinct();
                for il in 0..40 {
                    distinct[il] += d[il] as f64 / n_log as f64;
                }
            }
            dec.set_expert_log(0).unwrap();
            let expert_read: f64 = (0..40)
                .map(|il| distinct[il] * expert_bytes[il] as f64)
                .sum();
            let bytes_round =
                dense_window as f64 + expert_read + (cols - 1) as f64 * draft_bytes as f64;
            measured.push((
                cols,
                wall,
                gd,
                gw,
                host,
                nd,
                nb,
                labels,
                distinct,
                expert_read,
                bytes_round,
            ));
        }
        // 5. ablation, after both widths: the ablated windows are never accepted, which leaves no
        // hidden row for a later draft (the next depth starts from reset). Rep i runs every family
        // in turn on the window at pos - 4 (i + 1): behind the sequence, so every cell it reads is
        // written, and new tokens each rep, so the experts are not the last window's (a fixed
        // position runs cache-warm). Those cells are rewritten with the wrong recurrent state,
        // which only the timing survives; reset follows.
        dec.flush().unwrap();
        dec.set_span(reps > 0).unwrap();
        let skips: Vec<(&str, String)> = std::iter::once("")
            .chain(FAMILIES)
            .map(|f| {
                let all = FAMILIES[..8].join(",");
                (f, if f == "all" { all } else { f.to_string() })
            })
            .collect();
        let mut ablation = Vec::new();
        for &cols in &widths {
            if reps == 0 {
                ablation.push(Vec::new());
                continue;
            }
            let mut v: Vec<Vec<f64>> = vec![Vec::new(); skips.len()];
            for i in 0..reps {
                let q = pos - 4 * (i + 1);
                let pl = ples(q, cols);
                for (j, (_, skip)) in skips.iter().enumerate() {
                    dec.set_skip(skip).unwrap();
                    let (_, t) = dec
                        .window(&ids[q..q + cols], q as u32, &pl, &vec![greedy; cols])
                        .unwrap();
                    dec.accept(0);
                    v[j].push(t.unwrap().total_us);
                }
            }
            let abl: Vec<(&str, f64)> = skips
                .iter()
                .zip(v)
                .map(|((f, _), v)| (*f, median(v)))
                .collect();
            ablation.push(abl);
        }
        dec.set_skip("").unwrap();
        dec.set_span(false).unwrap();
        for ((cols, wall, gd, gw, host, nd, nb, labels, distinct, expert_read, bytes_round), abl) in
            measured.into_iter().zip(ablation)
        {
            let full = abl.first().map_or(f64::NAN, |a| a.1);
            let at = if reps > 0 {
                format!(" (ablation at positions {} … {})", pos - 4 * reps, pos - 4)
            } else {
                String::new()
            };
            println!(
                "\n### depth {depth}, {cols} columns{at}\n\
                 wall per round {:.0} µs = PLE gather {:.0} + draft call {:.0} + window call {:.0}\n\
                 GPU span: draft {gd:.0} µs, window {gw:.0} µs → host (span-round wall − GPU, same rounds) {host:.0} µs ({:.1} %)\n\
                 window: {nd} dispatches, {nb} barriers\n\
                 bytes per round {:.3} GB (dense {:.3}, experts {:.3} from {:.1} distinct / layer, drafts {:.3}) \
                 → {:.0} GB/s over the round wall, {:.0} GB/s over draft + window GPU",
                wall[3],
                wall[0],
                wall[1],
                wall[2],
                100.0 * host / wall[3],
                bytes_round / 1e9,
                dense_window as f64 / 1e9,
                expert_read / 1e9,
                distinct.iter().sum::<f64>() / 40.0,
                (cols - 1) as f64 * draft_bytes as f64 / 1e9,
                bytes_round / wall[3] / 1e3,
                bytes_round / (gd + gw) / 1e3,
            );
            if reps > 0 {
                println!(
                    "ablation (window GPU span, median of {reps} positions): full {full:.0} µs"
                );
            }
            for (f, us) in abl.iter().skip(1) {
                println!(
                    "  without {f:<8} {us:7.0} µs   family {:7.0} µs  {:5.1} % of the round wall",
                    full - us,
                    100.0 * (full - us) / wall[3]
                );
            }
            println!("per-dispatch timestamps (µs per round, dispatches), top 16:");
            for (l, us, n) in labels.iter().take(16) {
                println!("  {l:<34} {us:7.0}  {n}");
            }
            jl.row(json!({
                "kind": "width", "depth": depth, "cols": cols, "ablation_pos": [pos - 4 * reps, pos - 4],
                "end_pos": pos,
                "wall_us": {"ple": wall[0], "draft": wall[1], "window": wall[2], "round": wall[3]},
                "gpu_us": {"draft": gd, "window": gw},
                "host_us": host,
                "window_dispatches": nd, "window_barriers": nb,
                "distinct_per_layer": distinct.to_vec(),
                "bytes": {"round": bytes_round, "dense": dense_window, "experts": expert_read,
                          "drafts": (cols - 1) as u64 * draft_bytes},
                "ablation_us": abl.iter().map(|(f, us)| (if f.is_empty() { "full" } else { f }, us))
                    .map(|(f, us)| (f.to_string(), json!(us))).collect::<serde_json::Map<String, Value>>(),
                "timed_us": labels.iter().map(|(l, us, n)| json!([l, us, n])).collect::<Vec<_>>(),
            }))
            .unwrap();
        }
        if upward && di + 1 < depths.len() {
            // a chunk with MTP cells follows a plain step (as in `spec::generate_in`'s prompt loop)
            dec.draft(ids[pos], pos as u32, 0).unwrap();
            dec.step_quiet(ids[pos], pos as u32, &ples(pos, 1)).unwrap();
            pos += 1;
            assert!(
                dec.prefill_ready(pos as u32),
                "no chunk can follow at {pos}"
            );
        }
    }
    let p = jl.end(json!({})).unwrap();
    println!("\nwrote {}", p.display());
    dec.destroy();
    dw.free(&g);
}
