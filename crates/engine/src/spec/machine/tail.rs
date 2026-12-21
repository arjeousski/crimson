//! Keep the last full chunk when a small live append would evict it.
//! Repeating the append then replays its short tail from the prior prompt.
use super::*;

const NEAR: usize = 128;

fn would_lose_tail(slots: &[u32], keep: &[usize], end: usize, boundary: u32) -> bool {
    if slots.len() != CKPT_SLOTS {
        return false;
    }
    let i = slots.len() - 2;
    let last = slots[i + 1] as usize;
    slots[i] == boundary
        && keep.contains(&last)
        && end > last
        && end - last <= NEAR
        && boundary - slots[i - 1] >= 4 * Config::CKPT_EVERY as u32
        && shelf::checkpoint_victim(slots, |n| keep.contains(&(n as usize))) == Some(i)
}

impl Gen<'_> {
    /// Decide before the append adds new chunks to the session. A complete
    /// chunk followed by a partial tail identifies the editable boundary.
    pub(super) fn defer_append(&self, dec: &Decoder, sess: &Session) -> bool {
        if self.st.resume != Resume::Live
            || self.st.reused <= 262144
            || self.np - 1 <= self.st.reused
            || self.np - 1 - self.st.reused > NEAR
            || self.cfg.n > NEAR
            || self.cfg.ckpt_gen <= self.cfg.n
            || self.cfg.ckpt_every != Config::CKPT_EVERY
            || self.cfg.params.temp != 0.0
            || !self.cfg.prefill
            || !self.cfg.images.is_empty()
            || !self.spec
            || self.match_prefill
            || self.private_side
            || self.st.swarm.is_some()
            || !sess.marks.side.is_empty()
            || self.hdrs.iter().any(|&h| h > self.st.reused)
            || dec.seq_count() != 1
            || !dec.kv_q8
            || !std::env::var("CRIMSON_KEEP_TAIL").is_ok_and(|v| v == "1")
        {
            return false;
        }
        let [.., full, tail] = sess.marks.chunks.as_slice() else {
            return false;
        };
        let pf = crate::decode::pf_max() as usize;
        let slots = dec.checkpoints();
        pf == Config::CKPT_EVERY
            && full.len() == pf
            && full.end == tail.start
            && tail.len() < pf
            && slots.last().copied() == Some(tail.end as u32)
            && would_lose_tail(&slots, &self.keep, self.np - 1, full.end as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_append_preserves_every_old_depth() {
        let mut slots = Vec::new();
        for pos in (2048..500000).step_by(2048).chain([499999]) {
            if slots.len() == CKPT_SLOTS {
                let i = shelf::checkpoint_victim(&slots, |_| false).unwrap();
                slots.remove(i);
            }
            slots.push(pos);
        }
        let keep = [499999, 500073];
        let normal = shelf::checkpoint_victim(&slots, |p| keep.contains(&(p as usize))).unwrap();
        assert_eq!(slots[normal], 499712);
        let mut prior = slots.clone();
        prior.remove(normal);
        prior.push(500073);
        let resume = |s: &[u32], p| s.iter().rev().copied().find(|&n| n <= p);
        assert!(would_lose_tail(&slots, &keep, 500073, 499712));
        // Re-baselined for the fork's CKPT_SLOTS=48 eviction pattern (upstream wrote
        // these values against 24 slots); the depth-preservation loop below is the
        // property under test.
        assert_eq!(resume(&prior, 499950), Some(485376));
        assert_eq!(resume(&slots, 499950), Some(499712));
        for p in [23447, 121415, 244071, 371903, 474310] {
            assert_eq!(resume(&prior, p), resume(&slots, p));
        }
        assert!(!would_lose_tail(&slots, &keep, 500128, 499712));
        assert!(!would_lose_tail(&slots, &keep, 500073, 499711));
        assert!(!would_lose_tail(&slots, &[], 500073, 499712));
        assert!(!would_lose_tail(&slots[1..], &keep, 500073, 499712));
        assert!(!would_lose_tail(&slots, &[499712, 499999], 500073, 499712));
    }
}
