//! How the engine thread is set up.

use crate::tower::VisionOptions;
use engine::spec;
use std::time::Duration;

pub struct Options {
    /// Last load hit the device or host budget. Cleared on the next successful load.
    pub(crate) load_refused: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub(crate) shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub(crate) snapshot: Option<super::snapshot::Snapshot>,
    pub resources: crate::engine_worker::resources::Shared,
    pub worker_epoch: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pub chunk: std::sync::Arc<std::sync::atomic::AtomicU32>,
    pub batch: std::sync::Arc<std::sync::atomic::AtomicU32>,
    /// Cells of a sequence: up to 131072 on the card or more (tiered K/V cache) — with several resident
    /// sequences what each of them has (`engine::decode::seq_room`).
    pub ctx: u32,
    /// Cells per K/V plane on the card (`ctx`, or the ring of a tiered cache).
    pub hot: u32,
    /// Resident sequences (TODO MA2): conversations kept on the card side by side; 1 = one, the
    /// others wait in host memory.
    pub seqs: usize,
    /// Q8_0 K/V cells (the serving format at 131072) instead of F16.
    pub kv_q8: bool,
    /// MTP drafts per round (0 = no speculation) and the margin gate of the second draft.
    pub depth: spec::Depth,
    /// Suffix drafts (TODO C3 / C4); `None` = off.
    pub suffix: Option<spec::suffix::SuffixPolicy>,
    /// Static draft-head shortlist size (0 = full head) on top of a ring of 8,192 recent tokens.
    pub shortlist: usize,
    /// Free the card after this long without a request (`None` = keep the model loaded).
    pub idle: Option<Duration>,
    /// Load the model when the thread starts instead of with the first request (TODO TT5): that
    /// request then does not wait for the load. A load the card refuses is reported and tried again
    /// by the first request.
    pub preload: bool,
    /// Bytes that must stay free in each heap on top of the weights when loading.
    pub reserve: u64,
    /// Number of parked conversations and their shared byte budget.
    pub park: usize,
    pub park_budget: u64,
    /// XT81: checkpoints retained per parked conversation (newest first; protected ones
    /// always kept). Default 8 bounds the worst-case checkpoint bytes per entry (~0.5 GiB)
    /// so concurrent long sessions fit the host cache and the slot pool stays shared;
    /// sessions under 64k tokens keep all their checkpoints (the cap is for long entries).
    pub park_ckpt_keep: usize,
    /// All host KV and checkpoint buffers, including spares and temporary overlap.
    pub host_cache_budget: Option<u64>,
    /// Number of trunk blocks with routed experts in host memory.
    pub host_expert_layers: usize,
    pub placement: super::placement::Placement,
    /// Append one JSON line per generation round to this file (TODO B6); `None` = off.
    pub round_log: Option<std::path::PathBuf>,
    /// Parity tests only: the token IDs of every answer, which are its text.
    pub token_log: Option<std::path::PathBuf>,
    /// Image input (TODO V7): the mmproj file; `None` = text only, nothing of vision is built.
    pub vision: Option<VisionOptions>,
    /// `<|im_start|>` and the token of the role `system` behind it: where a prompt's system part ends,
    /// a checkpoint is kept ([`super::marks::header_marks`], TODO DC9 / TT1); `None` = unknown.
    pub turn_start: Option<u32>,
    pub system_role: Option<u32>,
    /// The think-close tag token id: where a generated think block ends, so the answer's
    /// reasoning-token count can be reported; `None` = unknown.
    pub think_end: Option<u32>,
}

impl Options {
    pub(crate) fn side_enabled(&self) -> bool {
        self.seqs == 1
            && self.kv_q8
            && self.vision.is_none()
            && std::env::var("AMD_H20_SIDE").as_deref() == Ok("1")
    }

    /// The measured serving configuration (TODO 6.6 / 7.7): 131072 cells in Q8_0, depth 2 with the
    /// margin gate 0.5 / 1, shortlist 40,960.
    pub fn serving() -> Options {
        Options {
            snapshot: None,
            shutdown: Default::default(),
            chunk: Default::default(),
            batch: Default::default(),
            resources: Default::default(),
            worker_epoch: Default::default(),
            load_refused: Default::default(),
            ctx: 131072,
            hot: engine::attn::kv_hot(131072, true),
            seqs: 1,
            kv_q8: true,
            depth: spec::Depth::SERVING,
            suffix: None,
            shortlist: 40960,
            idle: None,
            preload: false,
            reserve: 1 << 30,
            park: spec::Config::PARK,
            park_budget: spec::Config::PARK_BUDGET,
            park_ckpt_keep: 8,
            host_cache_budget: None,
            host_expert_layers: 0,
            placement: Default::default(),
            round_log: None,
            token_log: None,
            vision: None,
            turn_start: None,
            system_role: None,
            think_end: None,
        }
    }
}
