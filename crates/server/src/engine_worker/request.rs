//! A request's session and the statistics its sink gets.

use crate::worker::{GenRequest, GenStats, SessionTimes};
use engine::spec;
use std::time::Instant;

/// What the sink reports of `g`, including image encoding and parking before a cold reset.
pub(super) fn gen_stats(
    g: &spec::Generated,
    req: &GenRequest,
    load_s: f64,
    t_req: Instant,
    image: (usize, f64),
    session: SessionTimes,
) -> GenStats {
    let s = &g.stats;
    GenStats {
        prompt_n: req.prompt.len() - s.reused - s.prompt_unread,
        cache_n: s.reused,
        prefix_n: s.prefix,
        prompt_s: s.prompt_s,
        predicted_n: g.tokens.len(),
        predicted_s: s.gen_s,
        reasoning_n: 0,
        draft_n: s.drafted,
        draft_n_accepted: s.accepted,
        eog: g.eog,
        load_s,
        queue_s: 0.0,
        first_s: s.first_s,
        total_s: t_req.elapsed().as_secs_f64(),
        round_ms: s.round_s.iter().map(|x| x * 1e3).collect(),
        host_us: s.host.per_round_us(s.gen_s, s.rounds + s.plain_steps),
        short_miss: s.short_miss,
        mtp_short: s.mtp_short,
        mtp_probes: s.mtp_probes,
        bridge_rounds: s.bridge_rounds,
        bridge_drafted: s.bridge_drafted,
        bridge_accepted: s.bridge_accepted,
        image_n: req.images.len(),
        image_encoded: image.0,
        image_s: image.1,
        parked: s.parked,
        unparked: s.unparked,
        swap_s: s.swap_s,
        session,
    }
}
