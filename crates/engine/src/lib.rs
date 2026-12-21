//! GPU decode engine for Qwen4-35B-A3B (`qwen4exp`, UD-IQ4_XS) on the RX 7900 XTX.
//!
//! Kernel contract (TODO 4.4, details in `kernels/README.md`): every GPU kernel family has
//! - a `#[repr(C)]` argument struct that mirrors the shader's push-constant block byte for byte
//!   (device addresses + scalars, ≤ 256 B, no descriptors),
//! - a `record` function that appends its dispatch(es) to a [`gpu::Recorder`] (no host sync),
//! - a CPU reference function in plain f64/f32 built on the bit-exact `quant` dequantisers,
//! - an `#[ignore]`d GPU test that compares both on real model weights with a stated tolerance.

#[cfg(not(test))]
#[macro_use(eprintln)]
extern crate stdio;

pub mod attn;
pub mod budget;
pub mod cardfit;
pub mod decode;
pub mod gdn;
pub mod gemm;
pub mod hc;
pub mod matvec;
pub mod moe;
pub mod moe_cache;
pub(crate) mod moe_dynamic_pin;
pub(crate) mod moe_pin_select;
pub(crate) mod moe_static_pin;
mod pending;
pub mod ple;
pub mod sample;
pub mod spec;
pub mod vit;
pub mod weights;

/// Free-device-VRAM guard for `#[ignore]`d GPU scenario tests: true when at
/// least ~4 GiB of device VRAM is free (the card is not co-resident with
/// serving). Tests call this first and return early (counted pass, with a
/// printed skip reason) instead of OOM-panicking when run alongside serving.
/// GPU scenario tests belong in locked windows with main unloaded — see
/// `bench/WINDOWS.md` and `docs/kv-moe-test-plan.md`.
#[cfg(test)]
pub(crate) fn gpu_test_room() -> bool {
    let mut total = 0u64;
    let mut used = 0u64;
    if let Ok(cards) = std::fs::read_dir("/sys/class/drm") {
        for card in cards.flatten() {
            let dev = card.path().join("device");
            let rd = |n: &str| {
                std::fs::read_to_string(dev.join(n))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
            };
            total += rd("mem_info_vram_total").unwrap_or(0);
            used += rd("mem_info_vram_used").unwrap_or(0);
        }
    }
    let free = total.saturating_sub(used);
    if total == 0 || free < (4 << 30) {
        eprintln!(
            "gpu_test_room: skipping (free VRAM {free} B of {total} B) — GPU scenario \
             tests need an unloaded card; run in a locked window (bench/WINDOWS.md)"
        );
        return false;
    }
    true
}
