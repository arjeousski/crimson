//! cardfit startup-probe rehearsal (P2.0b increment 2): fills [`SolveInputs`] from real
//! sources — GGUF-metadata byte counts, prefill plans, host RAM — and prints `solve()`.
//! GPU-free by design (no HIP context beside a loaded server): card class, vram total, cap,
//! keep, ctx and seqs come from argv; BAR topology and plan shape from env. This is the
//! seed of the increment-3 startup wiring.
//!
//! Usage: `PF_F16=1 cargo run -p engine --example cardfit_probe -- <model-part-1-path>
//!        [card: xt|xtx|other] [vram_total_mib] [cap_mib|-] [keep_mib] [ctx] [seqs]`
//!
//! Env: `BAR_SEPARATE=1` (default; split-aperture boxes like the dev card's), `PF_F16`
//! (prefill-plan shape, "as in this process"), `PF_MAX_TOK` (resolved prefill chunk for the
//! pf_head term). q8 and the 900 MiB pool-target knob are pinned to serving values here;
//! increment 3 resolves them through the CLI > env chain.

use engine::cardfit::{CardKind, SolveInputs, device_weight_mib, expert_layer_mib, solve};
use engine::decode::Decoder;

fn num<T: std::str::FromStr>(args: &[String], idx: usize) -> Option<T> {
    args.get(idx)?.parse().ok()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model_path = args
        .first()
        .cloned()
        .or_else(|| std::env::var("AMD_ENGINE_MODEL").ok())
        .unwrap_or_else(|| panic!("usage: cardfit_probe <model-part-1-path> [...]"));
    let card = match args.get(1).map(String::as_str).unwrap_or("xt") {
        "xtx" => CardKind::Xtx,
        "other" => CardKind::Other,
        _ => CardKind::Xt,
    };
    let vram_total_mib = num(&args, 2).unwrap_or(20_463);
    let cap_mib = match args.get(3).map(String::as_str) {
        None | Some("-") => None,
        Some(s) => s.parse().ok(),
    };
    let keep_mib = num(&args, 4).unwrap_or(64);
    let ctx = num(&args, 5).unwrap_or(262_144);
    let seqs = num(&args, 6).unwrap_or(1);
    let bar_separate = std::env::var("BAR_SEPARATE")
        .map(|v| v != "0")
        .unwrap_or(true);
    let pf_max_tok = std::env::var("PF_MAX_TOK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1024);

    let model = gguf::Model::open(&model_path).expect("open GGUF model");
    let ts = model.tensors();

    // Byte-count breakdown — the numbers the placement prediction consumes.
    let mut shard0 = 0u64;
    let mut host_only = 0u64;
    let mut bar = 0u64;
    for t in ts {
        if t.shard != 0 {
            continue;
        }
        shard0 += t.n_bytes();
        if engine::weights::HOST_ONLY.contains(&t.name.as_str()) {
            host_only += t.n_bytes();
        } else if engine::weights::BAR.contains(&t.name.as_str()) {
            bar += t.n_bytes();
        }
    }
    let weights = device_weight_mib(ts, bar_separate);
    let layer = expert_layer_mib(ts);
    let pf1024 = Decoder::prefill_plan(ctx, 1024).bytes() >> 20;
    let pf2048 = Decoder::prefill_plan(ctx, 2048).bytes() >> 20;
    let host_ram = gpu::available_ram().expect("MemAvailable") >> 20;

    println!(
        "shard-0 tensors: {} MiB (HOST_ONLY {} MiB, BAR {} MiB)",
        shard0 >> 20,
        host_only >> 20,
        bar >> 20
    );
    println!("device_placeable = {weights} MiB (bar_separate={bar_separate})");
    println!("expert_layer = {layer} MiB");
    println!(
        "pf plans @ctx {ctx}: 1024 -> {pf1024} MiB, 2048 -> {pf2048} MiB, pf_max {pf_max_tok} -> {}",
        Decoder::prefill_plan(ctx, pf_max_tok).bytes() >> 20
    );
    println!("host_ram = {host_ram} MiB, vram_total = {vram_total_mib} MiB, cap = {cap_mib:?}");

    let inputs = SolveInputs {
        card,
        vram_total_mib,
        cap_mib,
        keep_mib,
        host_ram_mib: host_ram,
        weights_total_mib: weights,
        expert_layer_mib: layer,
        pf_1024_mib: pf1024,
        pf_2048_mib: pf2048,
        pf_max_tok,
        pf_max_plan_mib: Decoder::prefill_plan(ctx, pf_max_tok).bytes() >> 20,
        pf_f16: std::env::var("PF_F16").map(|v| v == "1").unwrap_or(true),
        ctx,
        seqs,
        q8: true,
        moe_target_mib: 900,
    };
    let s = solve(&inputs);
    println!("solved: {s:#?}");
}
