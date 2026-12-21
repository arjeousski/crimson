//! Per-subsystem DMA ledger (XT39): bytes and call counts of host<->device copies, categorised
//! by the recorder's current category. Pure accounting — no behaviour change, always on.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

static ENABLED: OnceLock<bool> = OnceLock::new();

/// Runtime flag: `DMA_LEDGER=0` disables the ledger (default on). Resolved once per process;
/// when off, [`dma_note`] costs a single cached load + branch and nothing is printed.
pub fn dma_enabled() -> bool {
    *ENABLED.get_or_init(|| match std::env::var("DMA_LEDGER") {
        Ok(v) => v.trim() != "0",
        Err(_) => true,
    })
}

/// Which subsystem a recorded copy belongs to. Default [`DmaCat::Other`]; semantic sites tag
/// their recorder (KV tier transfers, MoE expert DMA, prefill chunk recording).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DmaCat {
    /// Hot-ring <-> host KV cell transfers (`decode/tier.rs`).
    Kv,
    /// Prefill chunk recording: staging, PLE rows, GDN states, residual copies.
    Prefill,
    /// MoE expert-weight DMA: `ensure()` misses, ring-ahead streaming, registration, preload.
    Moe,
    /// Everything else (step/window/vision/checkpoint copies).
    Other,
}

impl DmaCat {
    fn slot(self) -> usize {
        match self {
            DmaCat::Kv => 0,
            DmaCat::Prefill => 1,
            DmaCat::Moe => 2,
            DmaCat::Other => 3,
        }
    }
}

/// `[bytes, calls]` per category, in [`DmaCat::slot`] order (Kv, Prefill, Moe, Other).
static DMA_LEDGER: [AtomicU64; 8] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Note one recorded copy of `bytes` bytes under `cat`.
pub fn dma_note(cat: DmaCat, bytes: u64) {
    if !dma_enabled() {
        return;
    }
    let i = cat.slot() * 2;
    DMA_LEDGER[i].fetch_add(bytes, Ordering::Relaxed);
    DMA_LEDGER[i + 1].fetch_add(1, Ordering::Relaxed);
}

/// Snapshot as `[(bytes, calls); 4]` in [Kv, Prefill, Moe, Other] order.
pub fn dma_snapshot() -> [(u64, u64); 4] {
    let mut out = [(0u64, 0u64); 4];
    for (i, o) in out.iter_mut().enumerate() {
        *o = (
            DMA_LEDGER[i * 2].load(Ordering::Relaxed),
            DMA_LEDGER[i * 2 + 1].load(Ordering::Relaxed),
        );
    }
    out
}
