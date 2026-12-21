//! Where a request starts: the state the decoder holds, a checkpoint of it, or a parked sequence.

use super::*;

/// Without conversation IDs only infer a rewrite when recent history survives
/// beyond the first edit. Skip generic final template tokens. A shared system
/// header alone, or a wholly replaced history, cannot distinguish two branches.
fn rewritten(old: &[u32], prompt: &[u32], same: usize) -> bool {
    const SPAN: usize = 128;
    let Some(end) = old.len().checked_sub(32) else {
        return false;
    };
    if end < same + SPAN {
        return false;
    }
    let anchor = &old[end - SPAN..end];
    if anchor.iter().all(|&t| t == anchor[0]) {
        return false;
    }
    prompt[same..].windows(SPAN).any(|w| w == anchor)
}

/// Brings the decoder to the longest prefix of `prompt` whose state is still at hand — the live
/// sequence, one of its checkpoints, or a parked sequence (which is brought back, or whose prefix
/// is copied back when the request branches off it early) — and parks the live
/// sequence first when this request leaves it early and `park` > 0. Returns the number of prompt
/// tokens whose state is kept (0 = the decoder was reset). The caller then installs the new marks.
pub(super) fn resume(
    dec: &mut Decoder,
    sess: &mut Session,
    st: &mut Stats,
    prompt: &[u32],
    spec: bool,
    park: usize,
    cold: Option<&chunks::Cold<'_>>,
) -> Result<usize> {
    let np = prompt.len();
    // Positions whose state can be kept: the common prefix with what the decoder holds, and never the
    // last prompt token (its step produces the first prediction). `r_live` = where the live sequence
    // can be resumed inside it.
    let same = common(prompt, &sess.seq[..sess.fed]).min(np - 1);
    // Keep prefix_n about token identity. Only cache_n is limited by the
    // arithmetic that produced each candidate's checkpoints.
    let limit = |n, m: &session::Marks| cold.map_or(n, |c| c.limit(n, &m.chunks));
    let usable = limit(same, &sess.marks);
    // `mut`: the lazy-park guard below cold-starts the request (r_live = 0) when
    // a resident entry's deferred copy-out is refused and the entry dropped.
    let mut r_live = if sess.spec != spec {
        0
    } else if sess.fed > 0 && sess.fed <= usable {
        sess.fed
    } else {
        dec.checkpoint_at(usable as u32).map_or(0, |c| c as usize)
    };
    // The same for the parked sequences: is one of them the better start?
    let mut shared = if sess.spec == spec { same } else { 0 };
    // Explicit siblings may use a closer checkpoint. The hint is never a
    // source of token identity, and shadow uses the original threshold.
    let requested = sess
        .hint
        .as_ref()
        .filter(|h| !h.shadow && h.parent.is_some());
    let now = Instant::now();
    let parent = |m: &session::Marks| {
        requested.is_some_and(|h| matches!(m.value(h, now), swarm::Value::Parent(_)))
    };
    let best = sess
        .shelf
        .iter()
        .filter(|s| s.spec == spec)
        .filter_map(|s| {
            let c = common(prompt, &s.seq).min(np - 1);
            shared = shared.max(c);
            let r = s.p.checkpoint_at(limit(c, &s.marks) as u32)? as usize;
            (r >= r_live + SWAP_MIN || (r > r_live && s.marks.preferred(sess.hint.as_ref(), now)))
                .then_some((r, s.used))
        })
        .max();
    // ... or another resident sequence (TODO MA2): its prefix is copied on the card and it stays
    // as it is. A parked sequence that reaches as far comes first: it leaves the shelf for it.
    let fork = (sess.fork_source(dec, prompt, spec, &mut shared, limit)).filter(|&(r, i)| {
        (r >= r_live + SWAP_MIN
            || (r > r_live
                && sess.away[i]
                    .as_ref()
                    .unwrap()
                    .marks
                    .preferred(sess.hint.as_ref(), now)))
            && best.is_none_or(|(b, _)| r > b)
    });
    let best = best.filter(|_| fork.is_none());
    st.prefix = shared;
    // A request that leaves the parked sequence before the end of that sequence's own prompt is
    // another branch of it (a sub-agent on the shared system prompt, an edited history): the
    // prefix is copied back and the sequence stays parked, so its own continuation still finds
    // all of it. A request that reaches the end of its prompt continues it: it comes back whole.
    // Two handed-over sequences cannot both stay (the shelf holds one set of host blocks): the
    // parked one then comes back whole as before.
    let mut stays = best.is_some_and(|(r, used)| {
        let s = sess.shelf.iter().find(|s| s.used == used).unwrap();
        common(prompt, &s.seq) + 1 < s.np
            && s.seq.len() >= r + SWAP_MIN
            && !(s.p.handed() && sess.fed > 0 && dec.parks_handed(sess.fed as u32))
    });
    if let (Some((_, used)), Some(h), Some(d)) = (best, &sess.hint, &mut st.swarm) {
        let s = sess.shelf.iter().find(|s| s.used == used).unwrap();
        d.retain = matches!(s.marks.value(h, now), swarm::Value::Parent(_));
        if !h.shadow && d.retain {
            // A second handed entry cannot be parked beside the source.
            // Keep the source and use the resident destination's own planes.
            stays = true;
        }
    }
    // The live sequence goes to host memory when this request leaves it before the end of its own
    // prompt (not the usual case of a re-rendered answer) and that costs at least SWAP_MIN tokens of
    // state. Its end gets a checkpoint first: a parked sequence resumes at checkpoints only.
    let t_swap = Instant::now();
    let leaves = sess.fed > 0 && same + 1 < sess.np && sess.fed >= r_live + SWAP_MIN;
    let other = best.is_some() || fork.is_some();
    let branch = parent(&sess.marks);
    let rewrite = leaves
        && !other
        && park > 0
        && sess.shelf.len() >= park
        && sess.spec == spec
        && rewritten(&sess.seq[..sess.np.min(sess.fed)], prompt, same);
    if branch || other || (leaves && !rewrite) {
        let keep = best.map(|(_, used)| used);
        sess.park_current(dec, st, park, keep, stays, Some(r_live))?;
    }
    // Lazy park: this request is about to write the decoder's planes for its own
    // session. Any resident entry must be copied out first (invariant 1) — unless
    // it is the entry this request resumes in place at its full length, which
    // then takes the no-copy fast path below and leaves the shelf.
    let keeping = best.as_ref().and_then(|&(r, used)| {
        let s = sess.shelf.iter().find(|s| s.used == used)?;
        (!stays && s.p.resident() && r == s.p.len() as usize).then_some(used)
    });
    if sess.shelf.iter().any(|s| s.p.resident()) {
        const MAX_COPY_OUT_RETRIES: usize = 64;
        let mut retries = 0usize;
        while let Some(i) = sess
            .shelf
            .iter()
            .position(|s| s.p.resident() && Some(s.used) != keeping)
        {
            // The entry this request resumes from (`best`) must never be dropped
            // here — the match below would not find it. Its copy-out refusal
            // propagates instead (a fresh failure mode; today's analogous case
            // cannot fail). Other residents may be dropped: the sequence is lost
            // exactly as a refused park loses it, and this request cold-starts.
            let is_best = best.as_ref().is_some_and(|&(_, u)| u == sess.shelf[i].used);
            match sess.copy_out_resident_entry(dec, i) {
                Ok(()) => {}
                Err(gpu::Error::OutOfBudget { need, free, .. }) if !is_best => {
                    if session::victim_retry_on() && retries < MAX_COPY_OUT_RETRIES {
                        retries += 1;
                        // Protect `best` (not just a resident `keeping`), else
                        // free_victims can trim/evict the entry restored below.
                        let protect = best.map(|(_, u)| u).or(keeping);
                        let freed =
                            sess.free_victims(dec, st, need.saturating_sub(free), protect);
                        if freed > 0 {
                            continue;
                        }
                    }
                    eprintln!("shelf: lazy copy-out refused; dropping resident entry");
                    let s = sess.shelf.remove(i);
                    dec.unpark_drop(s.p);
                    r_live = 0;
                    break;
                }
                Err(e) => return Err(e),
            }
        }
    }
    // a parked sequence that comes back at its end goes on as if it had never left
    let mut back = None;
    let (same, r_live) = match best {
        Some((resume, used)) => {
            let i = sess.shelf.iter().position(|s| s.used == used).unwrap();
            let s = &sess.shelf[i];
            st.cache_events.push(CacheEvent::Restore {
                tokens: s.seq.len(),
                handed: s.p.handed(),
                reused: resume,
                retained: stays,
                branch: common(prompt, &s.seq) + 1 < s.np
                    || st.swarm.as_ref().is_some_and(|d| !d.shadow && d.retain),
            });
            if stays {
                // used just now: the last to go when room is needed
                sess.clock += 1;
                sess.shelf[i].used = sess.clock;
                let t = Instant::now();
                dec.unpark_copy(
                    &sess.shelf[i].p,
                    resume as u32,
                    st.swarm.as_mut().map(|d| &mut d.copy_gpu_us),
                )?;
                if let Some(d) = &mut st.swarm {
                    d.copied(dec, resume, t);
                }
                sess.marks = sess.shelf[i].marks.clone();
            } else {
                let s = sess.shelf.remove(i);
                back = (resume == s.seq.len()).then_some((resume as u32, s.end_win, s.end_new));
                if s.p.resident() && resume == s.p.len() as usize {
                    // Lazy-park fast path: the planes provably still hold this
                    // sequence's cells (invariant 1 — the guard above copies out
                    // every other resident, and nothing wrote the planes for
                    // another session since the park): no page copy at all.
                    dec.unpark_resident(s.p, resume as u32)?;
                } else {
                    dec.unpark_prefix(s.p, resume as u32)?;
                }
                sess.marks = s.marks;
            }
            st.unparked = true;
            (resume, resume)
        }
        None => match fork {
            Some((r, from)) => {
                let t = Instant::now();
                dec.seq_fork_span(
                    from,
                    r as u32,
                    st.swarm.as_mut().map(|d| &mut d.copy_gpu_us),
                )?;
                if let Some(d) = &mut st.swarm {
                    d.copied(dec, r, t);
                }
                sess.marks = sess.away[from].as_ref().unwrap().marks.clone();
                st.forked = true;
                // its own checkpoint there: a later cut back must not depend on the other sequence
                checkpoint(dec, st, r, None, &[r])?;
                (r, r)
            }
            None => (usable, r_live),
        },
    };
    if st.parked || st.park_refused || st.unparked || st.forked {
        st.swap_s = t_swap.elapsed().as_secs_f64();
    }
    let at_end = !st.unparked && !st.forked && sess.fed > 0 && sess.fed == r_live;
    let start = if r_live == 0 {
        dec.reset()?;
        0
    } else {
        // Drop later checkpoints even if their tokens matched but their cuts differed.
        dec.checkpoint_trim(same as u32, false);
        if (st.unparked && stays) || st.forked {
            // the copy left the decoder at the checkpoint
        } else if st.parked && !st.unparked {
            // the live sequence was parked just now: the decoder still holds its cells, the
            // checkpoints went along with it
            dec.restore_from(&sess.shelf.last().unwrap().p, r_live as u32)?;
        } else if !at_end {
            dec.restore(r_live as u32)?;
        }
        if let Some((len, win, new)) = back {
            if win {
                dec.step_first(len);
            }
            if new {
                dec.checkpoint_drop(len);
            }
        }
        r_live
    };
    // one sequence too many: use the same policy (after the restore above, which may read it)
    while sess.shelf.len() > park {
        let i = (0..sess.shelf.len())
            .min_by_key(|&i| {
                let s = &sess.shelf[i];
                shelf::retention(s.seq.len() as u32, s.used, sess.clock)
            })
            .unwrap();
        sess.evict(dec, st, i, "shelf_count");
    }
    st.reused = start;
    st.resume = match () {
        _ if start == 0 => Resume::Reset,
        _ if st.unparked => Resume::Parked,
        _ if st.forked => Resume::Fork,
        _ if at_end => Resume::Live,
        _ => Resume::Checkpoint,
    };
    Ok(start)
}

/// The start of [`generate_in`]: [`resume`], a reset when an image cell lies where no chunk
/// reaches from that start, the image cells placed, and the prompt added to the draft shortlist,
/// each timed into `st` (TODO DC2). Return the start and its prefill plan.
pub(super) fn begin(
    dec: &mut Decoder,
    sess: &mut Session,
    st: &mut Stats,
    prompt: &[u32],
    plan: &images::Plan<'_>,
    cfg: &Settings<'_>,
    next: header::Incoming,
) -> Result<(usize, Chunks, bool)> {
    let (np, t) = (prompt.len(), Instant::now());
    let mut ch = Chunks::new(np, dec.ctx as usize);
    let match_prefill = next.match_prefill && cfg.prefill && cfg.images.is_empty();
    let cold = match_prefill.then_some(chunks::Cold {
        chunks: ch,
        headers: next.headers.as_deref().unwrap_or_default(),
    });
    let spec = cfg.depth.drafts() > 0;
    let mut start = resume(
        dec,
        sess,
        st,
        plan.ident(prompt),
        spec,
        cfg.park,
        cold.as_ref(),
    )?;
    // image cells that no chunk reaches from this start: the prompt is decoded from its beginning
    if start > 0 && cfg.prefill && (ch.end(start)..np - 1).any(|c| plan.is_image(c)) {
        dec.reset()?;
        (start, st.reused, st.resume) = (0, 0, Resume::Reset);
    }
    st.pre_resume_s = t.elapsed().as_secs_f64();
    plan.place(dec, start, np, cfg.prefill);
    let t = Instant::now();
    // whatever is in the context is likely to be produced again: make it draftable
    for &tok in prompt {
        dec.shortlist_add(tok);
    }
    st.pre_short_s = t.elapsed().as_secs_f64();
    sess.begin_prompt(start, next);
    if match_prefill {
        // Restore the half-chunk state too. It decides which arithmetic
        // a short tail after a 1024-token chunk must use.
        for batch in &sess.marks.chunks {
            ch.served(batch.start, batch.len());
        }
    }
    Ok((start, ch, match_prefill))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_shelf_preserves_other_conversations_on_history_rewrite() {
        let live: Vec<_> = (0..8000).collect();
        let mut next = live.clone();
        next.drain(1200..3200);
        next.extend(9000..9100);
        assert!(rewritten(&live, &next, common(&live, &next)));
        next[1200..].fill(42);
        assert!(!rewritten(&live, &next, common(&live, &next)));
        assert!(!rewritten(&live, &live[..5000], 5000));
    }
}
