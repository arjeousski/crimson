//! Counters, the per-round log and the result of a generation.

use super::*;

/// Counters of one generation.
#[derive(Default, Clone, Debug)]
pub struct Stats {
    /// Speculation rounds (draft + window) and plain steps of the generation phase.
    pub rounds: usize,
    pub pair_rounds: usize,
    pub prefill_wait_s: f64,
    pub swarm: Option<swarm::Decision>,
    pub plain_steps: usize,
    /// Drafts offered to the trunk and drafts it confirmed.
    pub drafted: usize,
    pub accepted: usize,
    /// accepted_at[i] / drafted_at[i] = acceptance of draft position i + 1.
    pub drafted_at: [usize; crate::decode::MAX_VERIFY_COLS],
    pub accepted_at: [usize; crate::decode::MAX_VERIFY_COLS],
    /// Wall seconds: prompt, generation (from the first round), and inside it the draft calls, the
    /// windows / steps and the host-side PLE gather.
    pub prompt_s: f64,
    pub gen_s: f64,
    pub draft_s: f64,
    pub trunk_s: f64,
    pub ple_s: f64,
    /// GPU seconds of the generation phase (only with [`Decoder::set_span`]).
    pub gpu_s: f64,
    /// Prompt tokens that were not decoded again: the decoder still held their state ([`Session`]).
    pub reused: usize,
    /// Prompt positions not reached because the request ended before its first prediction.
    pub prompt_unread: usize,
    /// Prompt tokens shared with the best sequence at hand, live or parked, whether or not a
    /// checkpoint reached that far (TODO TT2): `prefix - reused` were decoded again.
    pub prefix: usize,
    /// Wall seconds from the call until the first produced token is known (prompt + first round).
    pub first_s: f64,
    /// Checkpoints taken (prompt and generation) and their wall seconds (TODO 7.6).
    pub ckpts: usize,
    pub ckpt_s: f64,
    /// The decoder's sequence was moved to host memory / a parked one was brought back; wall seconds of
    /// both together.
    pub parked: bool,
    pub unparked: bool,
    pub swap_s: f64,
    /// The live sequence was to be parked and found no room (it is lost); parked sequences released
    /// for room; checkpoints of parked sequences given up for room (TODO MA5).
    pub park_refused: bool,
    pub evicted: usize,
    pub thinned: usize,
    pub trimmed: usize,
    pub cache_events: Vec<CacheEvent>,
    /// Resident sequences (TODO MA2): the one that took the request, whether the decoder changed to
    /// it for this request and the wall seconds of that; `forked`: the start was copied from another
    /// resident sequence (its seconds are in `swap_s`).
    pub seq: usize,
    pub switched: bool,
    pub switch_s: f64,
    pub forked: bool,
    /// Wall seconds of each round (or plain step) of the generation phase, in order (TODO B2): the
    /// per-round latency whose spread the benchmarks report.
    pub round_s: Vec<f32>,
    /// Where the host time of the generation phase goes (TODO B4).
    pub host: Timeline,
    /// The rounds sampled by the expert log ([`Decoder::set_expert_log`], TODO B5), in order.
    pub experts: Vec<ExpertRound>,
    /// Rejected drafts whose target token the draft shortlist did not hold: certain rejections, the
    /// head could not have proposed it (TODO B6). 0 without a shortlist.
    pub short_miss: usize,
    /// Rounds whose drafts came from the suffix index, and how many of those drafts were accepted
    /// (TODO C3; included in `rounds`, `drafted`, `accepted`).
    pub suffix_rounds: usize,
    pub suffix_accepted: usize,
    /// Rounds that extend MTP drafts, and the extra continuation tokens only.
    /// Accepted counts follow the same committed-column convention as suffix rounds.
    pub mtp_short: usize,
    pub mtp_probes: usize,
    pub bridge_rounds: usize,
    pub bridge_drafted: usize,
    pub bridge_accepted: usize,
    /// Every round and plain step of the generation phase, with [`Config::round_log`] (TODO B6).
    pub log: Vec<RoundLog>,
    /// Where the prompt started (TODO DC2).
    pub resume: Resume,
    /// Host seconds before the prompt's GPU work and before the first round (TODO DC2): finding the
    /// start (park, unpark, restore included), adding the prompt to the draft shortlist, and waiting
    /// for the request's suffix index after the prompt.
    pub pre_resume_s: f64,
    pub pre_short_s: f64,
    pub pre_join_s: f64,
}

/// Where a request's prompt started ([`Stats::resume`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Resume {
    /// From the first token: nothing of the decoder's state was kept.
    #[default]
    Reset,
    /// At the end of the live sequence, as it stood.
    Live,
    /// At one of the live sequence's checkpoints (also after parking it just now).
    Checkpoint,
    /// From a parked sequence, brought back or its prefix copied.
    Parked,
    /// From the prefix of another resident sequence, copied on the card (TODO MA2).
    Fork,
}

impl Resume {
    pub fn as_str(self) -> &'static str {
        match self {
            Resume::Reset => "reset",
            Resume::Live => "live",
            Resume::Checkpoint => "checkpoint",
            Resume::Parked => "parked",
            Resume::Fork => "fork",
        }
    }
}

/// Where the drafts of a round came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftSource {
    /// A plain step: nothing drafted.
    None,
    /// The MTP block.
    Mtp,
    /// The request-local suffix index (TODO C3).
    Suffix,
    /// MTP drafts followed by a matched continuation from the suffix index.
    Bridge,
}

impl DraftSource {
    pub fn as_str(self) -> &'static str {
        match self {
            DraftSource::None => "none",
            DraftSource::Mtp => "mtp",
            DraftSource::Suffix => "suffix",
            DraftSource::Bridge => "bridge",
        }
    }
}

/// One round (or plain step) of the generation phase ([`Config::round_log`], TODO B6).
#[derive(Clone, Debug)]
pub struct RoundLog {
    /// Position of the window's first column (the token decoded first).
    pub pos: u32,
    pub source: DraftSource,
    /// Drafts made, drafts verified (fewer when the margin gate cut the round), drafts accepted (the
    /// confirmed prefix); tokens taken = accepted + 1.
    pub drafted: u8,
    pub verified: u8,
    pub accepted: u8,
    /// Suffix and bridge rounds: length of the matched gram (3 … 8, 8 = 8 or longer); 0 otherwise (TODO M2).
    pub match_k: u8,
    /// Where the round started, when a suffix policy tracks it (also on its MTP rounds).
    pub region: Option<suffix::Region>,
    /// Top-2 logit margin of each MTP draft made, in order.
    pub margins: Vec<f32>,
    /// The first rejected draft's target token was outside the draft shortlist.
    pub short_miss: bool,
    /// Wall milliseconds of the draft call, of the window (or step) call and of the whole round.
    pub draft_ms: f32,
    pub verify_ms: f32,
    pub round_ms: f32,
    /// Per-round MoeCache delta (XT2 instrumentation): routed-expert misses, DMA runs and bytes,
    /// wall ms inside `ensure`, and per-layer miss counts (only spilled layers are nonzero).
    pub moe_misses: u32,
    pub moe_miss_runs: u16,
    pub moe_dma_bytes: u32,
    pub moe_dma_ms: f32,
    pub moe_layer_misses: [u8; 40],
    /// Missed `(layer, expert)` IDs this round (XT8 locality probe); empty unless logged.
    pub moe_miss_ids: Vec<(u8, u16)>,
}

/// One round sampled by the expert log (TODO B5).
#[derive(Clone, Debug)]
pub struct ExpertRound {
    /// Window columns and how many of them became part of the sequence.
    pub cols: u8,
    pub taken: u8,
    /// Distinct routed experts per layer over the columns ([`crate::decode::ExpertIds::distinct`]).
    pub distinct: [u8; crate::decode::N_LAYER],
    /// Wall seconds of the window call and of the whole round.
    pub trunk_s: f32,
    pub round_s: f32,
}

/// Checks [`Stats::log`] against the counters and tokens of `g` (TODO B6): one entry per round and plain
/// step, positions back to back from the end of the prompt, the taken tokens add up to the produced
/// ones, drafts and certain misses add up to [`Stats`]. `np` = prompt length.
pub fn check_log(g: &Generated, np: usize) -> std::result::Result<(), String> {
    let (s, l) = (&g.stats, &g.stats.log);
    let sum = |f: fn(&RoundLog) -> usize| l.iter().map(f).sum::<usize>();
    let want = [
        ("entries", l.len(), s.rounds + s.plain_steps),
        ("tokens", sum(|r| r.accepted as usize + 1), g.tokens.len()),
        ("verified", sum(|r| r.verified as usize), s.drafted),
        ("accepted", sum(|r| r.accepted as usize), s.accepted),
        (
            "bridge rounds",
            sum(|r| usize::from(r.source == DraftSource::Bridge)),
            s.bridge_rounds,
        ),
        (
            "bridge drafts",
            sum(|r| {
                if r.source == DraftSource::Bridge {
                    (r.verified as usize).saturating_sub(r.margins.len())
                } else {
                    0
                }
            }),
            s.bridge_drafted,
        ),
        (
            "bridge accepted",
            sum(|r| {
                if r.source == DraftSource::Bridge {
                    (r.accepted as usize).saturating_sub(r.margins.len())
                } else {
                    0
                }
            }),
            s.bridge_accepted,
        ),
        ("short_miss", sum(|r| r.short_miss as usize), s.short_miss),
        (
            "plain steps",
            l.iter().filter(|r| r.source == DraftSource::None).count(),
            s.plain_steps,
        ),
    ];
    for (k, got, want) in want {
        if got != want {
            return Err(format!("round log: {k} {got}, stats {want}"));
        }
    }
    let mut pos = np as u32 - 1;
    for (i, r) in l.iter().enumerate() {
        if r.pos != pos
            || r.accepted > r.verified
            || r.verified > r.drafted
            || (r.source == DraftSource::Mtp && r.margins.len() != r.drafted as usize)
            || (r.source == DraftSource::Suffix && !r.margins.is_empty())
            || (r.source == DraftSource::Bridge
                && (r.margins.is_empty()
                    || r.margins.len() >= r.verified as usize
                    || r.drafted != r.verified))
            || (r.short_miss && r.accepted == r.verified)
        {
            return Err(format!(
                "round log: entry {i} {r:?} (expected position {pos})"
            ));
        }
        pos += r.accepted as u32 + 1;
    }
    Ok(())
}

impl ExpertRound {
    /// Distinct experts summed over the layers.
    pub fn total(&self) -> u32 {
        self.distinct.iter().map(|&d| d as u32).sum()
    }
}

/// Result of [`generate`].
pub struct Generated {
    /// The produced tokens (the end-of-generation token included).
    pub tokens: Vec<u32>,
    /// True if an end-of-generation token stopped it.
    pub eog: bool,
    pub stats: Stats,
    /// Per round: (pos0, the drafts as the MTP block made them).
    pub drafts: Vec<(u32, Vec<u32>)>,
    /// Logits behind the first produced token ([`Config::first_logits`]).
    pub first_logits: Option<Vec<f32>>,
    /// [`Config::cancel`] or [`Config::on_tokens`] ended the generation.
    pub cancelled: bool,
}
