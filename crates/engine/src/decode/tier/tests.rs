use super::*;

/// (the sequence, its cells in host memory, handed over)
type Parked = (Vec<u32>, Vec<(u32, u32)>, bool);

/// A cache as the kernels see it: ring slots and host cells hold (cell, version); `seq[c]` = the
/// version of cell `c` of the sequence.
struct Model {
    hot: u32,
    t: Tier,
    seq: Vec<u32>,
    ring: Vec<(u32, u32)>,
    host: Vec<(u32, u32)>,
    version: u32,
    /// Cells read from host memory, refills, mirrors, cells read by the plain kernels, changes
    /// of form.
    seen: [u64; 5],
    /// The plain kernels run (TODO T3): slot = cell, nothing read from host memory.
    shallow: bool,
}

impl Model {
    fn copy(&mut self, r: Option<(u32, u32)>, to_host: bool) {
        let Some((from, to)) = r else { return };
        assert!(to - from <= self.hot);
        for c in from..to {
            let slot = (c % self.hot) as usize;
            if to_host {
                self.host[c as usize] = self.ring[slot];
            } else {
                self.ring[slot] = self.host[c as usize];
            }
        }
    }

    /// One submission at `pos`: `n` cells written, then columns at `pos + col` (col < `n`) read
    /// every cell up to their own position using the same cutoff for every round.
    fn run(&mut self, pos: u32, n: u32, bases: &[u32]) {
        assert_eq!(self.seq.len() as u32, pos);
        let next = crate::attn::shallow_for_write(self.shallow, self.hot, pos, n);
        self.seen[4] += (next != self.shallow) as u64;
        self.shallow = next;
        assert!(!next || (pos + n <= self.hot && pos + n <= 131072));
        let (refill, mirror) = self.t.before(self.hot, pos, n);
        self.seen[1] += refill.is_some() as u64;
        self.seen[2] += mirror.is_some() as u64;
        self.copy(refill, false);
        self.copy(mirror, true);
        for c in pos..pos + n {
            self.version += 1;
            self.seq.push(self.version);
            self.ring[(c % self.hot) as usize] = (c, self.version);
        }
        for &base in bases {
            assert!(base >= pos && base < pos + n);
            // a round of the kernel covers columns base .. base + 63
            let last = (base + 63).min(pos + n - 1);
            for c in 0..=last {
                let got = if self.shallow {
                    self.seen[3] += 1;
                    // A deeper second seat can force this same submission
                    // to read the oldest cells from the host instead.
                    if c + self.hot < ring_end(pos, n) {
                        assert_eq!(self.host[c as usize], self.ring[c as usize]);
                    }
                    self.ring[c as usize]
                } else if c + self.hot < ring_end(pos, n) {
                    self.seen[0] += 1;
                    self.host[c as usize]
                } else {
                    self.ring[(c % self.hot) as usize]
                };
                assert_eq!(
                    got,
                    (c, self.seq[c as usize]),
                    "cell {c} read at base {base}"
                );
            }
        }
    }

    /// The sequence is cut back to `len` (rejected columns, a restore).
    fn cut(&mut self, len: u32) {
        self.seq.truncate(len as usize);
    }
}

#[test]
fn new_prompt_after_wrap_uses_fresh_form() {
    use crate::attn::shallow_for_write;
    for hot in [4096, 41984, 106496] {
        let wrapped = shallow_for_write(true, hot, hot, 1);
        assert!(!wrapped);
        assert!(!shallow_for_write(wrapped, hot, hot - 2, 1));
        for n in [1, 406, 1024, 4096] {
            assert!(shallow_for_write(wrapped, hot, 0, n));
        }
    }
}

#[test]
fn plain_through_last_slot_and_mirror_for_mixed_pairs() {
    use crate::attn::{shallow_limit, shallow_next};
    for hot in [41984, 106496, 131072, 147456] {
        let limit = hot.min(131072);
        assert_eq!(shallow_limit(hot), limit);
        assert!(shallow_next(true, hot, limit));
        assert!(!shallow_next(true, hot, limit + 1));
        assert!(!shallow_next(false, hot, limit - 4095));
        assert!(shallow_next(false, hot, limit - 4096));
        // A cut after a wrap must restore slot zero for plain attention.
        let mut cut = Tier::replaced(hot + 1);
        assert_eq!(cut.before(hot, limit - 1, 1).0, Some((0, limit - 1)));
        assert!(Tier::covers(&[cut, cut], limit));
        assert!(!Tier::covers(&[cut, Tier::replaced(limit)], limit));
        if hot == limit {
            let mut direct = Tier::restored_ring(hot - 1);
            // No from-ring deferral anymore: the mirror rebuilds at grain pace,
            // capped per submission (MIRROR_CAP).
            let grain = ((hot - 1) / 1024 * 1024).clamp(HOT_AHEAD - 1024, MIRROR_CAP);
            assert_eq!(direct.before(hot, hot - 1, 1), (None, Some((0, grain))));
            assert!(Tier::covers(&[direct, cut], hot));
            direct.before(hot, hot, 1);
            assert!(!Tier::covers(&[direct, cut], hot));
        }
    }
}

#[test]
fn restored_ring_mirrors_at_grain() {
    // No from-ring deferral: host history rebuilds eagerly at grain pace.
    let mut t = Tier::restored_ring(3000);
    assert_eq!(t.before(8192, 3000, 4), (None, Some((0, 2048))));
    // A cut followed by a full ring write evicts the entire kept prefix.
    assert_eq!(t.before(8192, 2999, 8192), (None, Some((2048, 2999))));
    assert_eq!(t.before(8192, 2500, 1), (Some((0, 2500)), None));
    assert_eq!(t.sync(2501), Some((2048, 2501)));
    assert_eq!(t.before(8192, 0, 2048), (None, None));
    assert_eq!(t.before(8192, 2048, 1), (None, Some((0, 2048))));
}

#[test]
fn full_ring_at_a_partial_grain_then_cut_back() {
    let mut t = Tier::default();
    assert_eq!(t.before(4096, 0, 1001), (None, None));
    // The first round will need the whole prefix after the ring turns over.
    assert_eq!(t.before(4096, 1001, 4096), (None, Some((0, 1001))));
    // Treat the last 63 cells as padding. A restore into the old prefix
    // must read the mirror even though it ended inside the first grain.
    assert_eq!(t.before(4096, 1001 + 4033, 1), (None, Some((1001, 4096))));
    assert_eq!(t.before(4096, 999, 1), (Some((0, 999)), None));
}

#[test]
fn ring_and_host_hold_what_the_kernels_read() {
    let mut seed = 3u32;
    let mut rnd = move |n: u32| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) % n
    };
    for hot in [4096u32, 8192] {
        let ctx = 40_000u32;
        let mut m = Model {
            hot,
            t: Tier::default(),
            seq: Vec::new(),
            ring: vec![(u32::MAX, 0); hot as usize],
            host: vec![(u32::MAX, 0); ctx as usize],
            version: 0,
            seen: [0; 5],
            shallow: true,
        };
        let mut parked: Option<Parked> = None;
        // handovers, of which: the decoder went on inside the parked sequence
        let mut handed = [0u32; 2];
        for _ in 0..6000 {
            let pos = m.seq.len() as u32;
            match rnd(100) {
                // Include unaligned starts, partial rounds and complete ring overwrites.
                0..=9 if pos + 4096 <= ctx => {
                    let n = match rnd(4) {
                        0 => 4096,
                        1 => 2048,
                        _ => 1 + rnd(4096),
                    };
                    let bases: Vec<u32> = (0..n).step_by(64).map(|b| pos + b).collect();
                    m.run(pos, n, &bases);
                }
                // window of 1 … 4 columns, some rejected
                10..=69 if pos + 4 < ctx => {
                    let cols = 1 + rnd(4);
                    m.run(pos, cols, &[pos]);
                    m.cut(pos + rnd(cols + 1));
                }
                // restore to an earlier length, near or far
                70..=74 if pos > 0 => {
                    let back = if rnd(2) == 0 {
                        rnd(pos + 1)
                    } else {
                        rnd(300.min(pos + 1))
                    };
                    m.cut(pos - back);
                }
                // park the sequence, or bring the parked one back at a prefix
                75..=79 if pos > 0 => match parked.take() {
                    None => {
                        let r = m.t.sync(pos);
                        m.copy(r, true);
                        if rnd(2) == 0 {
                            // handed over (TODO T5; the decoder does it above `hot` cells, the
                            // rule holds at any length): the decoder goes on with host blocks
                            // that hold nothing, from a prefix of the parked sequence or from 0
                            let blank = vec![(u32::MAX, 0); ctx as usize];
                            let cells = std::mem::replace(&mut m.host, blank);
                            m.t.handed();
                            handed[0] += 1;
                            let keep = if rnd(2) == 0 { rnd(pos + 1) } else { 0 };
                            if keep > 0 {
                                let k = keep as usize;
                                m.host[..k].copy_from_slice(&cells[..k]);
                                m.t.m = keep; // old Tier::prefix(len) set m = len; method removed by the collapse
                                handed[1] += 1;
                            }
                            parked = Some((m.seq.clone(), cells, true));
                            m.cut(keep);
                        } else {
                            parked = Some((m.seq.clone(), m.host[..pos as usize].to_vec(), false));
                        }
                    }
                    Some((seq, cells, true)) => {
                        // its host blocks take the place of the decoder's
                        m.host = cells;
                        m.t = Tier::replaced(seq.len() as u32);
                        m.seq = seq;
                        let keep = rnd(m.seq.len() as u32 + 1);
                        m.cut(keep);
                    }
                    Some((seq, cells, false)) if cells.len() <= hot as usize => {
                        // Packed restoration replaces the ring, leaving the
                        // previous session's host bytes unusable.
                        m.host.fill((u32::MAX, 0));
                        m.ring[..cells.len()].copy_from_slice(&cells);
                        m.t = Tier::restored_ring(cells.len() as u32);
                        m.seq = seq;
                        let keep = rnd(m.seq.len() as u32 + 1);
                        m.cut(keep);
                    }
                    Some((seq, cells, false)) => {
                        m.host[..cells.len()].copy_from_slice(&cells);
                        m.t = Tier::replaced(cells.len() as u32);
                        m.seq = seq;
                        let keep = rnd(m.seq.len() as u32 + 1);
                        m.cut(keep);
                    }
                },
                _ if pos + 1 < ctx => m.run(pos, 1, &[pos]),
                _ => m.cut(0),
            }
        }
        let forms = hot == 4096 || (m.seen[3] > 10_000 && m.seen[4] > 4);
        assert!(
            m.seen[0] > 10_000 && m.seen[1] > 20 && m.seen[2] > 100 && forms,
            "the run did not exercise the tier: {:?}",
            m.seen
        );
        assert!(
            handed[0] > 10 && handed[1] > 3,
            "the run handed no host blocks over: {handed:?}"
        );
        println!("ring {hot}: {:?}, handed over {handed:?}", m.seen);
    }
}

#[test]
fn restored_ring_mirrors_through_the_last_wide_tile() {
    // At an exact grain the first tile reads only cells 0..1024 from
    // host memory. Later tiles read through 1032 before any new mirror.
    for n in 5..=15 {
        let mut t = Tier::restored_ring(3072);
        let (refill, mirror) = t.before(4096, 3072, n);
        assert_eq!(refill, None);
        let (from, to) = mirror.unwrap();
        assert_eq!(from, 0);
        assert!(to >= 1024 + n - 1 && to <= 3072);
    }
}
