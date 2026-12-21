//! What the HTTP layer hands to the one thread that owns the GPU.
//!
//! [`crate::engine_worker::run`] takes jobs in order. With two resident sequences,
//! compatible jobs can run together. Tests use a scripted worker on the same channel.

pub(crate) mod pixels;
pub use pixels::ImagePixels;

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// ≤ 0: greedy.
    pub temp: f32,
    /// The GPU sampler keeps 64 candidates: anything outside 1..=64 means 64.
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    /// Penalties over the last `last_n` tokens of prompt + answer (llama.cpp's penalties sampler):
    /// 1.0 / 0.0 / 0.0 are neutral.
    pub repeat: f32,
    pub freq: f32,
    pub present: f32,
    /// 0..=64 (the GPU sampler's history); 0 = no penalties.
    pub last_n: u32,
}

impl Sampling {
    /// The model card's settings with thinking ...
    pub const THINKING: Sampling = Sampling {
        temp: 1.0,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
        repeat: 1.0,
        freq: 0.0,
        present: 0.0,
        last_n: 64,
    };
    /// ... and without.
    pub const PLAIN: Sampling = Sampling {
        temp: 0.7,
        top_p: 0.8,
        present: 1.5,
        ..Sampling::THINKING
    };
}

/// One image of a prompt (TODO V7): its cells start at `prompt[at]` (all `<|image_pad|>`), `px` is what
/// the vision tower encodes, `id` names its content.
pub struct ImageInput {
    pub at: usize,
    pub id: u64,
    pub px: ImagePixels,
}

/// Short-lived scheduling hint. Never used for cache lookup or admission.
#[derive(Clone, Copy)]
pub struct SwarmPair {
    pub group: [u8; 64],
    pub role: u8,
}

impl SwarmPair {
    pub fn siblings(self, other: Self) -> bool {
        self.group == other.group && self.role != other.role
    }
}

pub struct Scope {
    pub owner: String,
    pub side: Option<usize>,
    pub tool_start: Option<u32>,
}

impl GenRequest {
    pub fn side(&self) -> Option<usize> {
        self.scope.as_ref().and_then(|s| s.side)
    }
}

pub struct GenRequest {
    pub scope: Option<Box<Scope>>,
    pub checkpoint: bool,
    pub checkpoint_read_only: bool,
    pub checkpoint_interval: u32,
    pub swarm_pair: Option<Box<SwarmPair>>,
    pub swarm: Option<Box<engine::spec::swarm::Hint>>,
    pub cache_prompt: bool,
    /// Require the same prefill arithmetic as an empty session.
    pub match_prefill: bool,
    pub prompt: Vec<u32>,
    /// The prompt's images, in order.
    pub images: Vec<ImageInput>,
    /// ≥ 1, and prompt + max_tokens fit the context.
    pub max_tokens: usize,
    pub sampling: Sampling,
    /// `None`: a different stream every request.
    pub seed: Option<u32>,
    /// `thinking_budget_tokens`: at most this many tokens inside the think block, which the prompt
    /// leaves open; `None` = unlimited.
    pub think_budget: Option<crate::budget::Budget>,
}

#[derive(Default, Clone, Debug)]
pub struct GenStats {
    /// Prompt tokens decoded for this request / taken from state the decoder still held.
    pub prompt_n: usize,
    pub cache_n: usize,
    /// Prompt tokens shared with the best sequence the engine held, live or parked (TODO TT2):
    /// `prefix_n - cache_n` were decoded again for want of a checkpoint.
    pub prefix_n: usize,
    pub prompt_s: f64,
    pub predicted_n: usize,
    pub predicted_s: f64,
    /// Tokens of the answer spent on reasoning (inside the think block); 0 when
    /// thinking is off or the close tag never appeared. Feeds
    /// `usage.completion_tokens_details.reasoning_tokens`.
    pub reasoning_n: usize,
    /// Drafts offered to the trunk / confirmed by it.
    pub draft_n: usize,
    pub draft_n_accepted: usize,
    /// An end-of-generation token ended it.
    pub eog: bool,
    /// The model was loaded for this request: seconds.
    pub load_s: f64,
    /// Seconds the job lay in the channel behind other jobs before the worker took it (TODO MA1; the
    /// load it waited for is `load_s`, not this).
    pub queue_s: f64,
    /// Seconds from the start of the prompt to the first produced token, and for the whole
    /// generation (prompt included; not the time in the queue, `queue_s`, or the load).
    pub first_s: f64,
    pub total_s: f64,
    /// Milliseconds of each generation round (draft + window, or one plain step), in order.
    pub round_ms: Vec<f32>,
    /// Host timeline of the generation, µs per round by part (TODO B4,
    /// `engine::spec::Timeline::per_round_us`); empty when unknown.
    pub host_us: Vec<(&'static str, f64)>,
    /// Rejected drafts whose target token was outside the draft shortlist (TODO B6).
    pub short_miss: usize,
    pub mtp_short: usize,
    pub mtp_probes: usize,
    pub bridge_rounds: usize,
    pub bridge_drafted: usize,
    pub bridge_accepted: usize,
    /// Images in the prompt, how many of them the vision tower encoded for this request (the others
    /// came from its cache), and the seconds that took (part of `total_s`, not of `prompt_s`).
    pub image_n: usize,
    pub image_encoded: usize,
    pub image_s: f64,
    /// The decoder's sequence was moved to host memory for this request / a parked one was brought
    /// back, and the seconds of both (part of `total_s`; of `prompt_s` unless the request reset the
    /// decoder with `cache_prompt: false`).
    pub parked: bool,
    pub unparked: bool,
    pub swap_s: f64,
    /// Where the prompt started and what the session bookkeeping cost.
    pub session: SessionTimes,
}

/// Where a request's prompt started and what keeping the sessions cost it (TODO DC2).
#[derive(Default, Clone, Debug)]
pub struct SessionTimes {
    pub h20: Option<serde_json::Value>,
    pub checkpoint: Option<serde_json::Value>,
    pub pair_rounds: usize,
    pub sibling_rounds: usize,
    pub prefill_wait_s: f64,
    pub swarm: Option<engine::spec::swarm::Decision>,
    /// "live", "checkpoint", "parked" or "reset" (`engine::spec::Resume`); empty when unknown.
    pub resume: &'static str,
    /// State checkpoints taken (prompt, generation, before a park) and their seconds.
    pub ckpt_n: usize,
    pub ckpt_s: f64,
    /// Tiered cache: changes of kernel form, their seconds, and the seconds of all ring ↔ host
    /// bookkeeping (copies, slot-map clears, the changes of form).
    pub flip_n: u64,
    pub flip_s: f64,
    pub tier_s: f64,
    /// Host seconds before the prompt's GPU work: finding the start (park, unpark, restore
    /// included), the draft shortlist, the wait for the suffix index after the prompt.
    pub pre_resume_s: f64,
    pub pre_short_s: f64,
    pub pre_join_s: f64,
    /// The live sequence found no room in host memory and is lost; parked sequences released and
    /// checkpoints of parked sequences given up for room (TODO MA5).
    pub park_refused: bool,
    pub evicted_n: usize,
    pub thinned_n: usize,
    pub cache_events: Vec<engine::spec::CacheEvent>,
    pub cache_memory: Option<engine::spec::CacheMemory>,
    /// Blocks promoted into the slot cache during the request (trunk caches, MTP cache); `None`
    /// without a slot cache.
    pub slot_promotions: Option<[u64; 2]>,
    /// The resident sequence that took the request, whether the decoder changed to it for this
    /// request, and the seconds of that (TODO MA2; 0 / false / 0 with one sequence).
    pub seq: usize,
    pub switched: bool,
    pub switch_s: f64,
}

#[derive(Debug, Clone)]
pub enum Failure {
    /// Private fork declined before generation. A fresh request can run serially.
    SideCheckpoint(String),
    /// The engine cannot take the request now (card busy, an earlier GPU error): 503.
    Unavailable(String),
    Internal(String),
}

/// One snapshot of the rendered prompt. Processed tokens include the reused prefix.
#[derive(Clone, Copy, Debug, Default)]
pub struct PromptProgress {
    pub total: usize,
    pub cache: usize,
    pub processed: usize,
    pub elapsed: std::time::Duration,
}

/// Receives one generation. Runs on the worker thread.
pub trait Sink: Send {
    fn prompt_progress(&mut self, _progress: PromptProgress) {}
    /// The produced tokens as they are taken; `false` ends the generation.
    fn tokens(&mut self, toks: &[u32]) -> bool;
    fn finish(self: Box<Self>, result: Result<GenStats, Failure>);
}

pub struct Job {
    pub req: GenRequest,
    pub sink: Box<dyn Sink>,
    /// Set when nobody waits for the answer any more.
    pub cancel: Arc<AtomicBool>,
    /// When the HTTP layer put the job into the channel ([`GenStats::queue_s`]).
    pub queued: std::time::Instant,
}

/// Requests to the GPU worker, handled in channel order.
pub enum Command {
    /// Generate for one chat request.
    Gen(Job),
    /// In-process only. Never accepted from HTTP or via the text sink.
    #[cfg(feature = "probe4")]
    Probe4(Box<crate::api::probe4::Job>),
    /// Free the card without stopping the process; the next chat reloads lazily.
    Unload {
        done: tokio::sync::oneshot::Sender<()>,
        // Keep the command bounded even if the client disconnects before the worker gets to it.
        _slot: Arc<tokio::sync::OwnedSemaphorePermit>,
    },
}

impl Command {
    /// Confirms a finished unload. The permit goes back first: whoever sees the answer may send the
    /// next control request at once, and only one is admitted at a time.
    pub fn unloaded(self) {
        if let Self::Unload { done, _slot } = self {
            drop(_slot);
            let _ = done.send(());
        }
    }
}
