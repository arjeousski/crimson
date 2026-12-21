//! Attribute Q8 errors using the same teacher-forced continuation for every path.
//! Diagnostic only. The release thresholds live in tests/kvq8.rs and tests/prefill.rs.
use super::super::{PrefillFormat, pf_max, prefill_format};
use super::*;
use crate::sample::SampleParams;

const PROMPT: usize = 2624;
const SCORE: usize = 128;
type Logits = Vec<Vec<f32>>;

fn stats(row: &[f32]) -> (Vec<f64>, usize, f64) {
    assert!(row.iter().all(|x| x.is_finite()));
    let best = (0..row.len())
        .max_by(|&i, &j| row[i].total_cmp(&row[j]))
        .unwrap();
    let next = (0..row.len())
        .filter(|&i| i != best)
        .map(|i| row[i])
        .fold(f32::MIN, f32::max);
    let mut p: Vec<_> = row
        .iter()
        .map(|&v| (f64::from(v) - f64::from(row[best])).exp())
        .collect();
    let z: f64 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= z);
    (p, best, f64::from(row[best] - next))
}

#[test]
fn logit_stats_are_shift_invariant() {
    let (a, best, margin) = stats(&[1., 3., -2.]);
    let (b, _, _) = stats(&[1001., 1003., 998.]);
    assert_eq!((best, margin), (1, 2.));
    assert_eq!(a, b);
    assert!((a.iter().sum::<f64>() - 1.).abs() < 1e-14);
}

fn report(name: &str, a: &Logits, b: &Logits, ids: &[u32]) {
    assert_eq!((a.len(), b.len()), (SCORE, SCORE));
    let mut rows = Vec::new();
    let (mut same, mut margin, mut dn) = (0, 0f64, 0.);
    for i in 0..SCORE {
        let (p, u, gap) = stats(&a[i]);
        let (q, v, _) = stats(&b[i]);
        let kl: f64 = p
            .iter()
            .zip(&q)
            .filter(|(x, _)| **x > 0.)
            .map(|(x, y)| x * (x / y.max(1e-300)).ln())
            .sum();
        assert!(kl.is_finite());
        let next = ids[PROMPT + i + 1] as usize;
        dn += p[next].max(1e-300).ln() - q[next].max(1e-300).ln();
        if u == v {
            same += 1;
        } else {
            margin = margin.max(gap);
        }
        rows.push((kl, PROMPT + i, u, v, gap));
    }
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    let sum = |rs: &[(f64, usize, usize, usize, f64)]| rs.iter().map(|r| r.0).sum::<f64>();
    println!(
        "{name}: mean {:.6} worst {:.6} top1 {same}/{SCORE} margin {margin:.4} nll {:+.6} mean_except_top3 {:.6}",
        sum(&rows) / SCORE as f64,
        rows[0].0,
        dn / SCORE as f64,
        sum(&rows[3..]) / (SCORE - 3) as f64
    );
    for &(kl, pos, u, v, gap) in &rows[..3] {
        println!("  position {pos} KL {kl:.6} picks {u} {v} reference margin {gap:.4}");
    }
}

#[test]
#[ignore = "needs the GPU and model"]
fn q8_paths() {
    if !crate::gpu_test_room() {
        return;
    }
    let wide_chunk = pf_max() as usize;
    assert!(wide_chunk > 512, "set PF_MAX_TOK=2048");
    assert_eq!(prefill_format(), PrefillFormat::F16, "set PF_F16=1");
    let weights = model::Weights::open(gguf::locate::model_path()).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&weights.model).unwrap();
    let text = std::env::var("KT_TEXT").unwrap_or_else(|_| "long".into());
    let offset = std::env::var("KT_OFFSET").map_or(0, |v| v.parse::<usize>().unwrap());
    println!("Q8 diagnostic {text} offset {offset}, chunks 512 and {wide_chunk}");
    let tokens = tok.encode(&gguf::locate::prompt(&text), true);
    let ids = &tokens[offset..offset + PROMPT + SCORE + 1];
    let ple: Vec<_> = model::ple::rows_for_sequence(&weights.cfg, ids)
        .iter()
        .flat_map(|r| model::ple::embedding(&weights, r))
        .collect();
    let pl = |p: usize, n: usize| &ple[p * 2048..(p + n) * 2048];
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &weights.model, 1 << 30).unwrap();
    let decoder = |q8| {
        Decoder::with_kv(
            &g,
            &dw,
            65536,
            weights.cfg.rms_eps,
            weights.cfg.rope_freq_base as f32,
            false,
            q8,
        )
        .unwrap()
    };
    let run = |dec: &mut Decoder, chunk: usize| -> Logits {
        dec.reset().unwrap();
        if chunk == 0 {
            for (p, &id) in ids[..PROMPT].iter().enumerate() {
                dec.step_quiet(id, p as u32, pl(p, 1)).unwrap();
            }
        } else {
            for p in (0..PROMPT).step_by(chunk) {
                let n = chunk.min(PROMPT - p);
                dec.prefill(&ids[p..p + n], p as u32, pl(p, n), false)
                    .unwrap();
            }
        }
        (PROMPT..PROMPT + SCORE)
            .map(|p| {
                dec.step(ids[p], p as u32, pl(p, 1), &SampleParams::greedy())
                    .unwrap();
                dec.logits().unwrap()
            })
            .collect()
    };
    let free = || g.budget(gpu::Heap::Device).unwrap().free();
    let before = free();
    let mut dec = decoder(false);
    let f16 = run(&mut dec, 0);
    report("F16 steps vs F16 prefill", &f16, &run(&mut dec, 512), ids);
    dec.destroy();
    // As in tests/tier.rs, device memory can take time to return after
    // destroying a decoder. Keep the allocator's usual reserve throughout.
    let start = std::time::Instant::now();
    while free() + (32 << 20) < before && start.elapsed().as_secs() < 60 {
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    let mut dec = decoder(true);
    let steps = run(&mut dec, 0);
    report("F16 steps vs Q8 steps", &f16, &steps, ids);
    let regular = run(&mut dec, 512);
    report("Q8 steps vs default", &steps, &regular, ids);
    report("F16 steps vs default", &f16, &regular, ids);
    let wide = run(&mut dec, wide_chunk);
    for (i, (a, b)) in regular.iter().zip(&wide).enumerate() {
        assert_eq!(a.len(), b.len());
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "chunk-dependent logits at {}",
            PROMPT + i
        );
    }
    println!("all {SCORE} Q8 logit rows match across chunk sizes");
    let pair = dec
        .pf
        .as_mut()
        .unwrap()
        .pair
        .take()
        .expect("use default Q8 pairing");
    for (name, f32) in [("sparse-f32", true), ("wmma", false)] {
        dec.pf.as_mut().unwrap().attn_f32 = f32;
        let got = run(&mut dec, 512);
        report(&format!("Q8 steps vs {name}"), &steps, &got, ids);
        report(&format!("F16 steps vs {name}"), &f16, &got, ids);
    }
    dec.pf.as_mut().unwrap().pair = Some(pair);
    dec.destroy();
    dw.free(&g);
}
