//! CARDFIT=1 startup wiring (P2.0b increment 3): fills the geometry gaps in [`Options`] — hot
//! residency, park and host-cache budgets — from card identity, GGUF tensor metadata and pure
//! startup probes. Explicit CLI flags always win; spill stays reserve-driven (`load_experts`),
//! so the solver's slot prediction is logged next to MoeCache's actual count and any drift
//! between the model and the allocator is visible on every load.

use super::options::Options;
use engine::cardfit::{CardKind, SolveInputs, device_weight_mib, expert_layer_mib, solve};
use engine::decode::{Decoder, PrefillFormat, pf_max, prefill_format};

/// Applies the solver to `opt` (no-op unless `CARDFIT=1`). `device_sel` is the raw `--device`
/// argument; `given` reports whether a CLI flag was passed. `Err` = a probe failed — the caller
/// decides whether that is fatal.
pub fn apply(
    opt: &mut Options,
    w: &model::Weights,
    device_sel: Option<&str>,
    given: impl Fn(&str) -> bool,
) -> Result<(), String> {
    if std::env::var("CARDFIT").as_deref() != Ok("1") {
        return Ok(());
    }
    let devs = gpu::devices().map_err(|e| format!("device probe: {e}"))?;
    let dev = match device_sel {
        Some(sel) => devs.iter().find(|d| {
            sel.parse::<usize>().ok().is_some_and(|i| d.index == i)
                || d.name.to_lowercase().contains(&sel.to_lowercase())
        }),
        None => None,
    }
    .or_else(|| devs.first())
    .ok_or_else(|| "no GPU device found".to_string())?;
    // BAR topology needs a Gpu handle (heap_index); split-aperture is the norm on discrete RDNA3,
    // so default to separate heaps and let CARDFIT_BAR_SEPARATE=0 override merged-heap boxes.
    let bar_separate = std::env::var("CARDFIT_BAR_SEPARATE")
        .map(|v| v != "0")
        .unwrap_or(true);
    let tensors = w.model.tensors();
    let inputs = SolveInputs {
        card: CardKind::classify(&dev.name),
        vram_total_mib: dev.vram >> 20,
        cap_mib: gpu::vram_cap().map(|b| b >> 20),
        keep_mib: gpu::device_keep() >> 20,
        host_ram_mib: gpu::available_ram().unwrap_or(0) >> 20,
        weights_total_mib: device_weight_mib(tensors, bar_separate),
        expert_layer_mib: expert_layer_mib(tensors),
        pf_1024_mib: Decoder::prefill_plan(opt.ctx, 1024).bytes() >> 20,
        pf_2048_mib: Decoder::prefill_plan(opt.ctx, 2048).bytes() >> 20,
        pf_max_tok: pf_max(),
        pf_max_plan_mib: Decoder::prefill_plan_bytes(opt.ctx) >> 20,
        pf_f16: prefill_format() == PrefillFormat::F16,
        ctx: opt.ctx,
        seqs: opt.seqs,
        q8: opt.kv_q8,
        moe_target_mib: engine::budget::moe_target_mib(),
    };
    let s = solve(&inputs);
    eprintln!(
        "cardfit: {} vram={} keep={} host_ram={} bar_sep={} pf_max={} -> hot={} chunk={} spill_pred={} target={} slots_pred={} ring={} pins={} feasible={}",
        dev.name,
        inputs.vram_total_mib,
        inputs.keep_mib,
        inputs.host_ram_mib,
        bar_separate,
        inputs.pf_max_tok,
        s.hot,
        s.chunk,
        s.spill_layers,
        s.moe_target_mib,
        s.moe_slots,
        s.prefill_ring,
        s.pins,
        s.feasible
    );
    if let Some(configured) = Decoder::prefill_chunk()
        && configured != s.chunk
    {
        eprintln!(
            "cardfit: WARNING predicted chunk {} != configured {configured}",
            s.chunk
        );
    }
    if !given("--kv-hot") {
        opt.hot = s.hot;
    }
    if !given("--park-budget") {
        opt.park_budget = s.park_budget_bytes;
    }
    if !given("--host-cache-budget") {
        opt.host_cache_budget = Some(s.host_cache_budget_bytes);
    }
    Ok(())
}
