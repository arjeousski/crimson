//! Generation loop with MTP speculation (TODO 6.1 / 6.5), the driver of research/01 §9.3 on the GPU:
//!
//! ```text
//! round:  drafts d_1..d_n = Decoder::draft(id_last, pos0, n)          (MTP block, greedy, chained)
//!         window [id_last, d_1..d_n] at pos0                          (trunk, one sample per column)
//!         accept: walk the columns; column i's sample t_i is taken; stop when t_i != d_{i+1} or t_i ends
//!         the generation; if every draft matched, the last column's sample is taken too
//!         id_last = the last taken sample, pos0 += columns accepted
//! ```
//! The trunk verifies by "sample and compare" (llama.cpp's greedy-draft rule), and every window column is
//! bit-identical to a plain step, so the produced tokens are the same with speculation on and off — for
//! greedy decoding and for sampling with the same random stream (one draw per produced token: the draws
//! of rejected columns are handed back).

use crate::decode::{CKPT_SLOTS, Decoder, MAX_COLS, Parked};
use crate::sample::N_VOCAB;
use crate::sample::{Mt19937, SampleParams};
use gpu::Result;
use std::time::Instant;

mod chunks;
use chunks::{Chunks, chunk_min};
mod header;
mod images;
mod machine;
pub use images::ImageCells;
mod resume;
mod route;
pub use machine::*;
use resume::begin;
mod timeline;
pub use timeline::Timeline;
mod events;
pub use events::{CacheEvent, CacheMemory, ParkAttempt};
mod stats;
pub use stats::*;
mod depth;
pub use depth::Depth;
mod accept;
pub use accept::{Verdict, column_draws, commit_draws, verdict};
mod session;
mod side;
#[cfg(feature = "probe4")]
pub use side::GroupTrace;
pub use side::{SideError, SideStart};
mod shelf;
pub mod suffix;
pub mod swarm;
mod victim;
mod victim_plan;
mod prefix_plan;
pub use session::{ParkOutcome, Session};
use session::{SWAP_MIN, checkpoint};
use timeline::{Probe, Side};

/// Token ids ranked by frequency in local source code and documentation (`data/draft_vocab.u32`, made by
/// the `draft_vocab` example): the static part of the draft-head shortlist.
static DRAFT_VOCAB: &[u8] = include_bytes!("../../../data/draft_vocab.u32");

/// The default draft shortlist (TODO 6.2): every control token (`special`, e.g. the end-of-turn and
/// thinking / tool tags — the frequency list comes from plain text and has none), then the `n` most
/// frequent tokens. Give it to [`Decoder::set_shortlist`].
pub fn draft_vocab(special: &[u32], n: usize) -> Vec<u32> {
    let mut v: Vec<u32> = special.iter().copied().filter(|&t| t < N_VOCAB).collect();
    v.extend(
        DRAFT_VOCAB
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .take(n),
    );
    v
}

/// Recent-token slots in the serving draft head, in addition to the static IDs.
pub const SHORTLIST_RING: u32 = 8192;

/// Check the server and benchmark option before opening the model or GPU.
/// Without MTP the option is inactive, even when the default is supplied.
pub fn parse_shortlist(value: &str, drafts: usize) -> std::result::Result<usize, String> {
    let n: usize = value
        .parse()
        .map_err(|_| "--shortlist expects a nonnegative integer".to_string())?;
    if drafts == 0 || n == 0 {
        return Ok(0);
    }
    let slice = crate::sample::SLICE as usize;
    if n < slice {
        return Err(format!(
            "--shortlist {n} needs at least {slice} static tokens. Use 0 for the full vocabulary."
        ));
    }
    Ok(n)
}

/// Requested static IDs including control tokens. Zero disables the shortlist.
/// The decoder filters duplicates and rounds down to complete sampler slices.
pub fn shortlist_ids(special: &[u32], requested: usize) -> Vec<u32> {
    if requested == 0 {
        return Vec::new();
    }
    let mut ids = draft_vocab(special, requested.saturating_sub(special.len()));
    ids.truncate(requested);
    ids
}

/// `p` for the token that follows `seq` and then `more`, with the draw `rnd`: `hist` = their last
/// `p.n_hist` tokens. With neutral penalties the history stays empty (llama.cpp leaves the penalties
/// sampler out then).
fn with_hist(mut p: SampleParams, rnd: f64, seq: &[u32], more: &[u32]) -> SampleParams {
    p.rnd = rnd;
    let want = if p.penalties_on() {
        p.n_hist as usize
    } else {
        0
    };
    let n = want.min(seq.len() + more.len());
    let from_seq = n.saturating_sub(more.len());
    let tail = seq[seq.len() - from_seq..]
        .iter()
        .chain(&more[more.len() - (n - from_seq)..]);
    for (h, &t) in p.hist.iter_mut().zip(tail) {
        *h = t;
    }
    p.n_hist = n as u32;
    p
}

fn common(a: &[u32], b: &[u32]) -> usize {
    let n = a.iter().zip(b).take_while(|(a, b)| a == b).count();
    images::complete_prefix(&a[..n])
}

/// Test hook of [`Config`]: gets the round index and may change that round's drafts.
pub type Tamper<'a> = &'a mut dyn FnMut(usize, &mut Vec<u32>);

/// Streaming hook of [`Config`].
pub type OnTokens<'a> = &'a mut dyn FnMut(&[u32]) -> bool;

/// What [`generate`] needs besides the prompt.
pub struct Config<'a> {
    /// Tokens to produce at most.
    pub n: usize,
    /// Drafts per round and how many of them to verify ([`Depth`]; [`Depth::Off`] = plain decoding,
    /// no MTP at all).
    pub depth: Depth,
    /// Sampler settings; `rnd` is replaced per token from `rng` (0 without one). `n_hist` = how many
    /// of the last tokens (prompt included, as llama-server counts them) the penalties see, at most
    /// [`crate::sample::MAX_HIST`]; `hist` is filled per token, and per window column with the drafts
    /// before it, so speculation does not change the result.
    pub params: SampleParams,
    pub eog: &'a [u32],
    /// Test hook: may change the drafts of a round (round index, drafts) before they are verified.
    pub tamper: Option<Tamper<'a>>,
    /// Download the logits behind the first produced token (1 MB; for tests).
    pub first_logits: bool,
    /// Feed the prompt through quiet windows of [`MAX_COLS`] tokens instead of single steps.
    pub prompt_window: bool,
    /// Feed the prompt through prefill chunks of 512 / 64 tokens where possible (TODO 7.1). Unlike the
    /// windows this is not bit-identical to steps: the chunk GEMMs round their operands to f16.
    pub prefill: bool,
    /// Take a checkpoint about every this many prompt tokens (0 = only at the prompt end), so a request
    /// whose history was edited resumes near the edit (TODO 7.6).
    pub ckpt_every: usize,
    /// The same every this many produced tokens (0 = never): the next request renders the answer as
    /// history, which leaves the produced sequence somewhere inside it.
    pub ckpt_gen: usize,
    /// Sequences kept in host memory besides the live one (0 = none; see [`Session`]).
    pub park: usize,
    /// Gets the produced tokens as they are taken (one call per step or round, 1 … `depth` + 1
    /// tokens, the end-of-generation token included). `false` ends the generation after them (a stop
    /// string, a client that went away); the session then holds the sequence up to these tokens.
    pub on_tokens: Option<OnTokens<'a>>,
    /// Set from another thread to give up: checked before every prompt chunk / window / step and
    /// before every round. Cancelling leaves the last completed prefix available for reuse.
    pub cancel: Option<&'a std::sync::atomic::AtomicBool>,
    /// Keep a [`RoundLog`] of every round in [`Stats::log`] (TODO B6).
    pub round_log: bool,
    /// Suffix drafts (TODO C3 / C4): when the sequence's last k tokens occurred earlier in it and k
    /// reaches the policy's minimum for the current region, a round verifies the tokens that followed (up
    /// to the active verify width minus one) instead of MTP drafts. Only with speculation on; `None` = off. Like any draft
    /// source it cannot change the tokens.
    pub suffix: Option<suffix::SuffixPolicy>,
    /// The prompt's images (TODO V6), in order; their cells hold `<|image_pad|>` in the prompt. Needs a
    /// decoder built with vision ([`Decoder::with_vision`]) and `prefill`.
    pub images: &'a [ImageCells<'a>],
}

impl Config<'_> {
    /// Defaults for serving: prompt checkpoints every 1,024 tokens, generation checkpoints every 256,
    /// up to eight parked sequences within the 10 GiB shelf budget (and one of them handed over
    /// with its host blocks, see [`Session`]).
    pub const CKPT_EVERY: usize = 1024;
    pub const CKPT_GEN: usize = 256;
    pub const PARK: usize = 8;
    /// Default byte budget for parked conversations, configurable via [`Session::set_park_budget`].
    pub const PARK_BUDGET: u64 = 4 << 30;
}

/// Prompt-checkpoint interval: `CKPT_EVERY` when set to a valid number, else [`Config::CKPT_EVERY`].
/// Resolved once and cached — serving configuration is fixed for the life of the process.
pub fn ckpt_every() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CKPT_EVERY")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(Config::CKPT_EVERY)
    })
}

/// Feeds `prompt` from an empty sequence (token by token: there is no prefill path yet) and produces up
/// to `cfg.n` tokens.
pub fn generate(
    w: &model::Weights,
    dec: &mut Decoder,
    prompt: &[u32],
    rng: Option<&mut Mt19937>,
    cfg: Config,
) -> Result<Generated> {
    generate_in(w, dec, &mut Session::default(), prompt, rng, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortlist_option_with_and_without_drafts() {
        for v in ["1", "33", "34", "1024", "4095"] {
            assert!(parse_shortlist(v, 2).is_err());
            assert_eq!(parse_shortlist(v, 0), Ok(0));
        }
        for v in ["-1", "1.5", "bad"] {
            assert!(parse_shortlist(v, 2).is_err());
        }
        assert_eq!(parse_shortlist("0", 2), Ok(0));
        assert_eq!(parse_shortlist("40960", 0), Ok(0));
        assert!(shortlist_ids(&[1, 2], 0).is_empty());
    }

    #[test]
    fn shortlist_static_count_includes_controls_and_stops_at_available_ids() {
        let special = [N_VOCAB - 1, N_VOCAB - 2];
        for (requested, expected) in [
            (4096, 4096),
            (4097, 4096),
            (8191, 4096),
            (8192, 8192),
            (40959, 36864),
            (40960, 40960),
            (40961, 40960),
        ] {
            let size = parse_shortlist(&requested.to_string(), 2).unwrap();
            let ids = shortlist_ids(&special, size);
            assert!(ids.starts_with(&special));
            assert_eq!(
                Decoder::shortlist_static_len(&ids, SHORTLIST_RING).unwrap(),
                expected
            );
        }
        let all = shortlist_ids(&special, usize::MAX);
        assert!(all.len() <= DRAFT_VOCAB.len() / 4 + special.len());
        let n = Decoder::shortlist_static_len(&all, SHORTLIST_RING).unwrap();
        assert!(n <= all.len() && n.is_multiple_of(crate::sample::SLICE as usize));
    }

    #[test]
    fn penalty_history() {
        let on = SampleParams {
            present: 1.5,
            n_hist: 4,
            ..SampleParams::bench()
        };
        let hist = |p: SampleParams| p.hist[..p.n_hist as usize].to_vec();
        // the last four of sequence + drafts, whichever part they come from
        assert_eq!(
            hist(with_hist(on, 0.5, &[1, 2, 3, 4, 5, 6], &[])),
            [3, 4, 5, 6]
        );
        assert_eq!(
            hist(with_hist(on, 0.5, &[1, 2, 3, 4, 5, 6], &[7])),
            [4, 5, 6, 7]
        );
        assert_eq!(
            hist(with_hist(on, 0.5, &[1], &[7, 8, 9, 10, 11])),
            [8, 9, 10, 11]
        );
        // shorter than the window
        assert_eq!(hist(with_hist(on, 0.5, &[1, 2], &[7])), [1, 2, 7]);
        // the full window
        let seq: Vec<u32> = (0..200).collect();
        let full = SampleParams { n_hist: 64, ..on };
        assert_eq!(hist(with_hist(full, 0.5, &seq, &[900, 901])).len(), 64);
        assert_eq!(
            hist(with_hist(full, 0.5, &seq, &[900, 901]))[..2],
            [138, 139]
        );
        assert_eq!(
            hist(with_hist(full, 0.5, &seq, &[900, 901]))[62..],
            [900, 901]
        );
        // neutral penalties or no window: off
        let off = SampleParams { present: 0.0, ..on };
        assert_eq!(with_hist(off, 0.5, &seq, &[]).n_hist, 0);
        assert_eq!(
            with_hist(SampleParams { n_hist: 0, ..on }, 0.5, &seq, &[]).n_hist,
            0
        );
    }
}
