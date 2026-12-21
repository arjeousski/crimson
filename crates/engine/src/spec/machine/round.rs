//! A round in its parts: what it drafts, its window, the accept rule (TODO MA3). A generation with
//! the decoder to itself runs them in one go (`solo.rs`); two that share a window run them side by
//! side (`spec/pair.rs`).

use super::*;

/// A round between [`Gen::round_begin`] and [`Gen::round_end`].
pub struct Round {
    pub(super) t_round: Instant,
    pub(super) id_last: u32,
    pub(super) pos0: usize,
    /// MTP drafts to ask for (0 with a suffix proposal, or when nothing may be drafted: the MTP
    /// cache still takes this position's cell when speculation is on).
    pub(super) n_mtp: usize,
    /// Most drafts this round verifies.
    cap: usize,
    adaptive: adaptive::Choice,
    proposal: Option<suffix::Proposal>,
    bridge_cap: usize,
    bridge_k: u8,
    dpol: Depth,
    /// Filled by [`Gen::round_window`].
    drafts: Vec<u32>,
    drafted: usize,
    depth: usize,
    margins: Vec<f32>,
    pub(super) draft_s: f64,
    pub(super) gpu_us: f64,
}

/// What a round's window decodes ([`Gen::round_window`]).
pub struct Columns {
    pub toks: Vec<u32>,
    pub ples: Vec<f32>,
    pub params: Vec<SampleParams>,
}

impl<'a> Gen<'a> {
    /// Ends the rounds: the generation's time is booked.
    pub(super) fn rounds_done(&mut self) {
        self.st.gen_s = self.t_gen.elapsed().as_secs_f64();
        self.st.host = self.tl;
        self.phase = Phase::Done;
    }

    /// The start of a round: `None` when the generation is over (enough tokens, an end token, the
    /// request cancelled) — otherwise the checkpoint that is due inside the answer and what this
    /// round drafts. `most` = the most drafts the round may verify (a round that shares its window
    /// has fewer columns); `ckpt` = false: no checkpoint (the decoder's fields are another
    /// sequence's: the second one of a shared window takes its checkpoint when it is alone again).
    pub fn round_begin(
        &mut self,
        dec: &mut Decoder,
        most: usize,
        ckpt: bool,
    ) -> Result<Option<Round>> {
        assert_eq!(self.phase, Phase::Rounds);
        let (np, cfg, spec) = (self.np, self.cfg, self.spec);
        if self.seq.len() - np >= cfg.n || self.eog || self.cancelled || self.gone() {
            self.cancelled |= !(self.seq.len() - np >= cfg.n || self.eog);
            // Ignore small output caps when forecasting longer responses.
            if !self.private_side && cfg.n >= 256 {
                dec.expert_answer_length(self.produced());
            }
            self.rounds_done();
            return Ok(None);
        }
        let t_round = Instant::now();
        let pos0 = self.pos0;
        let id_last = self.seq[pos0];
        // ... and somewhere inside the answer: keep points there too
        if ckpt && cfg.ckpt_gen > 0 && pos0 - self.last_ck >= cfg.ckpt_gen {
            let t = Instant::now();
            checkpoint(dec, &mut self.st, pos0, spec.then_some(id_last), &self.keep)?;
            self.tl.ckpt_s += t.elapsed().as_secs_f64();
            self.last_ck = pos0;
        }
        let left = cfg.n - (self.seq.len() - np);
        let room = dec.ctx as usize - pos0;
        assert!(room > 0, "context full");
        let depth = cfg.depth.drafts().min(left - 1).min(room - 1).min(most);
        let mut r = Round {
            t_round,
            id_last,
            pos0,
            n_mtp: 0,
            cap: 0,
            adaptive: adaptive::Choice::Bypass,
            proposal: None,
            bridge_cap: most.min(dec.verify_cols() - 1).min(room - 1).min(left - 1),
            bridge_k: 0,
            dpol: cfg.depth,
            drafts: Vec::new(),
            drafted: 0,
            depth: 0,
            margins: Vec::new(),
            draft_s: 0.0,
            gpu_us: 0.0,
        };
        if depth == 0 {
            return Ok(Some(r));
        }
        // TODO C3: a long enough earlier match proposes the drafts instead of the MTP block
        r.proposal = cfg.suffix.and_then(|pol| {
            self.region = pol.track(self.region, &self.seq[self.index.len()..]);
            self.index.feed(&self.seq[self.index.len()..]);
            let kmin = pol.min_k[self.region as usize]?;
            self.index.propose(r.bridge_cap).filter(|p| p.k >= kmin)
        });
        r.dpol = cfg
            .suffix
            .map_or(cfg.depth, |p| p.depth(self.region, cfg.depth));
        r.cap = r
            .dpol
            .drafts()
            .min(MAX_COLS - 1)
            .min(left - 1)
            .min(room - 1)
            .min(most);
        // with a proposal the MTP cache still takes this position's cell (and the last window's
        // accepted columns), so that a later MTP round finds it level with the sequence
        r.n_mtp = if r.proposal.is_some() { 0 } else { r.cap };
        r.adaptive = self
            .adaptive
            .choose(r.n_mtp, self.region == suffix::Region::Call);
        if r.adaptive == adaptive::Choice::Short {
            // Reserve the one-draft round for MTP. A bridge would undo the backoff.
            r.n_mtp = 1;
            r.cap = 1;
            r.bridge_cap = 1;
        }
        Ok(Some(r))
    }

    /// Whether the round is a plain step in a generation of its own: nothing may be drafted.
    pub(super) fn plain(&self, r: &Round) -> bool {
        r.cap == 0 && r.proposal.is_none()
    }

    /// The round's window: the token to decode and the drafts behind it (`d` = what the MTP block
    /// drafted, [`Round::n_mtp`] of them), their PLE rows and sampler parameters.
    pub fn round_window(
        &mut self,
        r: &mut Round,
        d: &[crate::sample::Pick],
        hooks: &mut Hooks<'_>,
    ) -> Columns {
        let cfg = self.cfg;
        let mut t = Instant::now();
        let mut mg = [0f32; MAX_COLS - 1];
        let (mut drafts, drafted, n_margins, depth) = match r.proposal.as_ref() {
            Some(p) => {
                let n = p.tokens.len();
                self.st.suffix_rounds += 1;
                (p.tokens.clone(), n, 0, n)
            }
            None if r.cap == 0 => (Vec::new(), 0, 0, 0),
            None => {
                let drafts: Vec<u32> = d.iter().map(|o| o.token).collect();
                self.drafts_log.push((r.pos0 as u32, drafts.clone()));
                for (m, o) in mg.iter_mut().zip(d) {
                    *m = o.margin;
                }
                // a doubtful draft is not worth its window column
                (
                    drafts,
                    r.cap,
                    d.len(),
                    r.dpol.verify(&mg[..d.len()]).min(r.cap),
                )
            }
        };
        drafts.truncate(depth);
        // Keep the existing suffix and margin choices. A bridge only extends
        // a complete MTP prefix in spare solo columns. Pair rounds allow one
        // draft, so they cannot qualify.
        if n_margins > 0
            && n_margins == depth
            && depth < r.bridge_cap
            && let Some(pol) = cfg.suffix
            && let Some(min_k) = pol.min_k[self.region as usize]
            && self.bridge
        {
            let stop = |t: &u32| cfg.eog.contains(t) || pol.marks.is_some_and(|m| m.contains(t));
            if !drafts.iter().any(stop)
                && let Some(p) = self.index.bridge(&drafts, min_k, r.bridge_cap)
            {
                drafts.extend(p.tokens.into_iter().take_while(|t| !stop(t)));
                if drafts.len() > depth {
                    r.bridge_k = p.k as u8;
                }
            }
        }
        let drafted = drafted + (drafts.len() - depth);
        let depth = drafts.len();
        if let Some(f) = hooks.tamper.as_mut()
            && !self.plain(r)
        {
            f(self.st.rounds, &mut drafts);
            assert_eq!(drafts.len(), depth);
        }
        self.tl.compare_s += lap(&mut t);
        // window [id_last, d_1..d_n]
        let mut toks = vec![r.id_last];
        toks.extend(&drafts);
        let mut ples = std::mem::take(&mut self.window_ple);
        gather::window(self.w, &self.seq[..r.pos0], &toks, &mut ples);
        let dp = lap(&mut t);
        self.st.ple_s += dp;
        self.tl.ple_s += dp;
        // one random draw per column from a copy of the stream; only the taken ones are consumed
        // column c samples the token after toks[c]: its penalty history ends with the drafts before it
        let params: Vec<SampleParams> = column_draws(hooks.rng.as_deref(), toks.len())
            .into_iter()
            .enumerate()
            .map(|(c, rnd)| with_hist(cfg.params, rnd, &self.seq, &drafts[..c]))
            .collect();
        self.tl.params_s += lap(&mut t);
        (r.drafts, r.drafted, r.depth) = (drafts, drafted, depth);
        r.margins = mg[..n_margins].to_vec();
        Columns { toks, ples, params }
    }

    /// The end of a round whose window gave `samples` (one per column of [`Gen::round_window`]):
    /// the accept rule, the sequence, the statistics, the token callback. `col0` = the round's first
    /// column in the decoder's last window; `second`: the columns are the second sequence's of a
    /// shared window ([`Decoder::pair_window`]). `trunk_s` / `gpu_us`: the window's wall seconds and
    /// GPU microseconds.
    #[allow(clippy::too_many_arguments)]
    pub fn round_end(
        &mut self,
        dec: &mut Decoder,
        r: Round,
        samples: &[u32],
        (col0, second): (u32, bool),
        trunk_s: f64,
        gpu_us: f64,
        hooks: &mut Hooks<'_>,
    ) -> Result<()> {
        let (np, cfg) = (self.np, self.cfg);
        let (depth, drafts) = (r.depth, &r.drafts);
        self.st.trunk_s += trunk_s;
        let mut t = Instant::now();
        let experts = dec.take_expert_ids();
        self.st.gpu_s += 1e-6 * (r.gpu_us + gpu_us);
        if self.seq.len() == np {
            self.st.first_s = self.t0.elapsed().as_secs_f64();
            if cfg.first_logits {
                self.first_logits = Some(dec.window_logits(col0)?);
            }
            lap(&mut t);
        }
        let source = match (&r.proposal, self.plain(&r)) {
            (Some(_), _) => DraftSource::Suffix,
            (None, true) => DraftSource::None,
            (None, false) if r.bridge_k > 0 => DraftSource::Bridge,
            (None, false) => DraftSource::Mtp,
        };
        let v = verdict(drafts, samples, cfg.eog);
        for n in &mut self.st.drafted_at[..v.taken.len().min(depth)] {
            *n += 1;
        }
        for n in &mut self.st.accepted_at[..v.confirmed] {
            *n += 1;
        }
        // the shortlist is still the one the drafts came from: the ring takes new tokens below
        let short_miss = matches!(source, DraftSource::Mtp | DraftSource::Bridge)
            && v.confirmed < r.margins.len()
            && v.rejected
                .is_some_and(|tk| dec.in_shortlist(tk) == Some(false));
        self.st.short_miss += short_miss as usize;
        let taken = v.taken;
        self.tl.compare_s += lap(&mut t);
        // columns that became part of the sequence: id_last and the confirmed drafts before the last sample
        let n_cols = taken.len();
        if second {
            dec.pair_accept(n_cols as u32);
        } else {
            dec.accept(n_cols as u32);
        }
        commit_draws(hooks.rng.as_deref_mut(), n_cols);
        if source == DraftSource::Mtp {
            self.adaptive.commit(r.adaptive, n_cols - 1);
            self.st.mtp_short += usize::from(r.adaptive == adaptive::Choice::Short);
            self.st.mtp_probes += usize::from(r.adaptive == adaptive::Choice::Probe);
        }
        if source == DraftSource::None {
            self.st.plain_steps += 1;
        } else {
            self.st.rounds += 1;
            self.st.drafted += depth;
            self.st.accepted += n_cols - 1;
        }
        if source == DraftSource::Suffix {
            self.st.suffix_accepted += n_cols - 1;
        }
        if source == DraftSource::Bridge {
            self.st.bridge_rounds += 1;
            self.st.bridge_drafted += depth - r.margins.len();
            self.st.bridge_accepted += (n_cols - 1).saturating_sub(r.margins.len());
        }
        self.eog = v.eog;
        for &t in &taken {
            dec.shortlist_add(t);
        }
        self.seq.extend(&taken);
        self.pos0 += n_cols;
        self.tl.commit_s += lap(&mut t);
        if let Some(f) = hooks.on_tokens.as_mut() {
            self.cancelled = !f(&taken);
        }
        self.tl.stream_s += lap(&mut t);
        let round_s = r.t_round.elapsed().as_secs_f32();
        self.st.round_s.push(round_s);
        if cfg.round_log {
            let cur = dec.moe_cache_stats().unwrap_or_default();
            let md = cur.delta(&self.moe_prev);
            self.moe_prev = cur;
            let miss_ids = dec.moe_miss_ids().unwrap_or_default();
            self.st.log.push(RoundLog {
                pos: (self.pos0 - n_cols) as u32,
                source,
                drafted: r.drafted as u8,
                verified: depth as u8,
                accepted: (n_cols - 1) as u8,
                match_k: r.proposal.as_ref().map_or(r.bridge_k, |p| p.k as u8),
                region: (source != DraftSource::None)
                    .then_some(())
                    .and(cfg.suffix.map(|_| self.region)),
                margins: r.margins.clone(),
                short_miss,
                draft_ms: (1e3 * r.draft_s) as f32,
                verify_ms: (1e3 * trunk_s) as f32,
                round_ms: 1e3 * round_s,
                moe_misses: md.misses as u32,
                moe_miss_runs: md.miss_runs as u16,
                moe_dma_bytes: md.dma_bytes as u32,
                moe_dma_ms: (1e3 * md.dma_s) as f32,
                moe_layer_misses: md.layer_misses.map(|m| m.min(255) as u8),
                moe_miss_ids: miss_ids,
            });
        }
        if let Some(e) = experts {
            self.st.experts.push(ExpertRound {
                cols: e.cols as u8,
                taken: n_cols as u8,
                distinct: e.distinct(),
                trunk_s: trunk_s as f32,
                round_s,
            });
        }
        Ok(())
    }

    /// Books a draft call of `r`'s round that took `wall` seconds (`gpu_us` on the card).
    pub(super) fn drafted(&mut self, r: &mut Round, wall: f64, gpu_us: f64) {
        r.draft_s = wall;
        self.st.draft_s += wall;
        r.gpu_us += gpu_us;
    }

    pub(super) fn timeline(&mut self) -> &mut Timeline {
        &mut self.tl
    }
}
