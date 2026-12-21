use engine::decode::{Decoder, N_LAYER};
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;

/// Print the per-layer expert-usage table, sparsest (fewest unique experts) first.
/// `limit` caps how many layers are printed; `None` prints all.
fn print_ranking(counts: &[[u32; 256]; N_LAYER], limit: Option<usize>) {
    let mut rows: Vec<(usize, u32, f64, f64, f64)> = (0..N_LAYER)
        .map(|il| {
            let mut c = counts[il].to_vec();
            c.sort_unstable_by(|a, b| b.cmp(a));
            let total: u32 = c.iter().sum();
            let uniq = c.iter().filter(|&&x| x > 0).count() as u32;
            let pct = |k: usize| 100.0 * c[..k].iter().sum::<u32>() as f64 / total.max(1) as f64;
            (il, uniq, pct(64), pct(128), pct(192))
        })
        .collect();
    rows.sort_by_key(|r| (r.1, r.0));
    println!("Layer | Unique/256 | Top-64 % | Top-128 % | Top-192 %");
    println!("------+------------+----------+-----------+----------");
    for &(il, uniq, p64, p128, p192) in rows.iter().take(limit.unwrap_or(N_LAYER)) {
        println!("L{il:02}   | {uniq:3}/256    |  {p64:5.1}%  |  {p128:5.1}%  |  {p192:5.1}%");
    }
}

fn main() {
    let path = std::env::var("AMD_ENGINE_MODEL").expect("AMD_ENGINE_MODEL");
    let ctx: u32 = std::env::var("AMD_ENGINE_CTX")
        .ok()
        .and_then(|c| c.parse().ok())
        .unwrap_or(65536);
    let w = model::Weights::open(&path).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 3000 << 20).unwrap();
    let mut dec = Decoder::with_vision(
        &g,
        &dw,
        ctx,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
        ctx,
        false,
    )
    .unwrap();
    dec.set_expert_log(1).unwrap();

    let tok_lib = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    // Prompt sources: AMD_ENGINE_PROMPT_FILES (newline-separated paths) wins; then
    // AMD_ENGINE_PROMPTS (semicolon-separated inline text); else one technical default.
    let jobs: Vec<(String, String)> = if let Ok(list) = std::env::var("AMD_ENGINE_PROMPT_FILES") {
        list.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let p = l.trim().to_string();
                let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {p}: {e}"));
                let name = std::path::Path::new(&p)
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| p.clone());
                (name, text)
            })
            .collect()
    } else if let Ok(p) = std::env::var("AMD_ENGINE_PROMPTS") {
        p.split(';')
            .filter(|s| !s.trim().is_empty())
            .enumerate()
            .map(|(i, s)| (format!("prompt{i}"), s.trim().to_string()))
            .collect()
    } else {
        vec![(
            "default".to_string(),
            "Explain how a modern GPU executes a mixture-of-experts transformer layer, including token routing, memory coalescing, and speculative decoding.".to_string(),
        )]
    };
    let n_tokens: u32 = std::env::var("AMD_ENGINE_TOKENS")
        .ok()
        .and_then(|t| t.parse().ok())
        .unwrap_or(300);

    let mut total = [[0u32; 256]; N_LAYER];
    for (pi, (name, text)) in jobs.iter().enumerate() {
        let mut ids = tok_lib.encode(text, true);
        let max_prompt = (ctx as usize).saturating_sub(n_tokens as usize + 8);
        ids.truncate(max_prompt.max(1));
        let mut seq = ids.clone();
        let mut pos = 0u32;
        for &t in &ids[..ids.len() - 1] {
            let prev = [
                pos.checked_sub(1).map(|i| seq[i as usize]),
                pos.checked_sub(2).map(|i| seq[i as usize]),
            ];
            let ple = model::ple::embedding(&w, &model::ple::rows(&w.cfg, t, prev));
            dec.step_quiet(t, pos, &ple).unwrap();
            pos += 1;
        }

        let mut counts = [[0u32; 256]; N_LAYER];
        let mut cur = *ids.last().unwrap();
        let p = [SampleParams::greedy()];
        for _ in 0..n_tokens {
            let prev = [
                pos.checked_sub(1).map(|i| seq[i as usize]),
                pos.checked_sub(2).map(|i| seq[i as usize]),
            ];
            let ple = model::ple::embedding(&w, &model::ple::rows(&w.cfg, cur, prev));
            let (picks, _) = dec.window(&[cur], pos, &ple, &p).unwrap();
            dec.accept(1);
            if let Some(ex) = dec.take_expert_ids() {
                for il in 0..N_LAYER {
                    for &e in &ex.ids[il * 8..(il + 1) * 8] {
                        counts[il][e as usize] += 1;
                        total[il][e as usize] += 1;
                    }
                }
            }
            cur = picks[0].token;
            seq.push(cur);
            pos += 1;
        }
        println!(
            "== {name} (job {pi}: {} tok in, {n_tokens} gen) ==",
            ids.len()
        );
        print_ranking(&counts, None);
    }

    println!(
        "== aggregate ({} jobs x {n_tokens} tokens), sparsest first ==",
        jobs.len()
    );
    print_ranking(&total, None);

    dec.destroy();
    dw.free(&g);
}
