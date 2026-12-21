use super::*;

const B: u64 = Config::PARK_BUDGET;

#[test]
fn long_main_survives_four_short_branches() {
    // At each switch park the departing live sequence. The fourth child
    // displaces the first child, and returning to main needs no further eviction.
    let mut shelf = Vec::new();
    for used in 1..=4 {
        for i in victims(&shelf, 3, B, 1 << 30, None, false, false)
            .unwrap()
            .into_iter()
            .rev()
        {
            shelf.remove(i);
        }
        shelf.push(Entry {
            tokens: if used == 1 { 60000 } else { 3000 },
            ..e(1, used, false)
        });
    }
    assert_eq!(shelf.iter().map(|e| e.used).collect::<Vec<_>>(), [1, 3, 4]);
    assert_eq!(
        victims(&shelf, 3, B, 1 << 30, Some(1), false, false),
        Some(vec![])
    );
    assert!(retention(60000, 1, 100) < retention(3000, 100, 100));
}

#[test]
fn custom_limits() {
    let shelf = [e(1, 1, false), e(1, 2, false), e(1, 3, false)];
    assert_eq!(
        victims(&shelf, 3, 8 << 30, 3 << 30, Some(2), true, false),
        Some(vec![0])
    );
    assert_eq!(
        victims(&shelf, 3, 2 << 30, 2 << 30, None, false, false),
        Some(vec![0, 1, 2])
    );
    assert_eq!(victims(&shelf, 0, B, 1, None, false, false), None);
}

#[test]
fn victims_never_pick_a_resident_entry() {
    // Lazy-park invariant 2: a resident entry (its payload is still in the
    // decoder's planes — the only copy) is never an eviction candidate, even
    // when it is the least valuable by retention. Its small charge still counts
    // against the budget; if excluding it makes room impossible, the refusal
    // stands instead of evicting it.
    let shelf = [e(1, 1, false), e_res(1, 2), e(1, 3, false)];
    // 2.5 GiB budget + 1 GiB incoming: two entries must go. Retention order
    // (equal tokens → oldest first) takes index 0, then the walk skips the
    // resident (index 1) and takes index 2.
    assert_eq!(
        victims(&shelf, 3, 5 << 29, 1 << 30, None, false, false),
        Some(vec![0, 2])
    );
    // Only a resident left and still no room: refusal, not eviction of it.
    let only = [e_res(1, 1)];
    assert_eq!(
        victims(&only, 3, 1 << 30, 1 << 30, None, false, false),
        None
    );
}

#[test]
fn retained_checkpoints_keeps_newest_n() {
    let live = [100, 200, 300, 400, 500];
    let (retained, drop) = retained_checkpoints(&live, &[], 2);
    assert_eq!(retained, [400, 500]);
    assert_eq!(drop, [100, 200, 300]);
    // cap at/above the count: no-op
    let (retained, drop) = retained_checkpoints(&live, &[], 48);
    assert_eq!(retained, live);
    assert!(drop.is_empty());
}

#[test]
fn retained_checkpoints_protected_always_kept() {
    // Protected checkpoints survive even above the cap; oldest unprotected go first.
    let live = [100, 200, 300, 400, 500];
    let (retained, drop) = retained_checkpoints(&live, &[100, 500], 2);
    assert_eq!(retained, [100, 400, 500]);
    assert_eq!(drop, [200, 300]);
    // cap 0: only protected remain
    let (retained, drop) = retained_checkpoints(&live, &[500], 0);
    assert_eq!(retained, [500]);
    assert_eq!(drop, [100, 200, 300, 400]);
}

fn e(gib: u64, used: u64, handed: bool) -> Entry {
    Entry {
        bytes: gib << 30,
        tokens: 1000,
        used,
        handed,
        resident: false,
    }
}

/// A lazy-park entry: its payload is still in the decoder's planes.
fn e_res(gib: u64, used: u64) -> Entry {
    Entry {
        resident: true,
        ..e(gib, used, false)
    }
}

#[test]
fn room() {
    let shelf = [e(1, 1, false), e(1, 2, false), e(1, 3, false)];
    // full shelf: the least recently used goes
    assert_eq!(
        victims(&shelf, 3, B, 1 << 30, None, false, false),
        Some(vec![0])
    );
    // the sequence that comes back whole leaves the shelf: nothing has to go for the count
    assert_eq!(
        victims(&shelf, 3, B, 1 << 30, Some(1), false, false),
        Some(vec![])
    );
    // it stays (only a prefix is copied back): another one goes, never the kept one
    assert_eq!(
        victims(&shelf, 3, B, 1 << 30, Some(1), true, false),
        Some(vec![1])
    );
    assert_eq!(
        victims(&shelf, 3, B, 1 << 30, Some(3), true, false),
        Some(vec![0])
    );
    // the byte budget (4 GiB): two go for 3 GiB, the kept one is not among them
    assert_eq!(
        victims(&shelf, 3, B, 3 << 30, Some(2), true, false),
        Some(vec![0, 2])
    );
    // no room beside the kept one: nothing goes
    assert_eq!(victims(&shelf, 3, B, 4 << 30, Some(2), true, false), None);
    assert_eq!(
        victims(&shelf[..1], 1, B, 1 << 30, Some(1), true, false),
        None
    );
    assert_eq!(
        victims(&shelf[..1], 1, B, 1 << 30, Some(1), false, false),
        Some(vec![])
    );
    // TODO MA5: the kept one leaves, so the new one has the whole budget — two of 2.2 GiB swap
    let big = [e(3, 1, false)];
    assert_eq!(
        victims(&big, 3, B, 3 << 30, Some(1), false, false),
        Some(vec![])
    );
    assert_eq!(victims(&big, 3, B, 3 << 30, Some(1), true, false), None);
    // ... and a third one beside them goes only when the two that stay do not fit
    let two = [e(1, 1, false), e(3, 2, false)];
    assert_eq!(
        victims(&two, 3, B, 3 << 30, Some(2), false, false),
        Some(vec![])
    );
    assert_eq!(
        victims(&two, 3, B, 4 << 30, Some(2), false, false),
        Some(vec![0])
    );
    // handed over: an older handed-over sequence goes whatever the count ...
    let shelf = [e(0, 1, true), e(1, 2, false)];
    assert_eq!(
        victims(&shelf, 3, B, 1 << 20, None, false, true),
        Some(vec![0])
    );
    // ... unless it is the one that comes back (it gives its blocks) — and two cannot stay
    assert_eq!(
        victims(&shelf, 3, B, 1 << 20, Some(1), false, true),
        Some(vec![])
    );
    assert_eq!(victims(&shelf, 3, B, 1 << 20, Some(1), true, true), None);
    // a copied live sequence beside a handed-over one that stays
    assert_eq!(
        victims(&shelf, 3, B, 1 << 20, Some(1), true, false),
        Some(vec![])
    );
}

fn candidate(used: u64) -> Candidate {
    // tokens passed explicitly (B4): the fixture has no seq, so use the value the
    // old slots.last()-derived field carried.
    Candidate::new(60, 9, used, false, false, vec![1, 2, 4, 8, 9], &[1, 8])
}

#[test]
fn thin_just_enough_after_mandatory_evictions() {
    let shelf = [candidate(3), candidate(1), candidate(2)];
    let live = candidate(4);
    // Capacity already forces index 1 out. One more byte means just one slot on index 2.
    let p = plan(&shelf, &live, 3, 179, None, false, 10).unwrap();
    assert_eq!(p.gone, [1]);
    assert_eq!(p.thin, [(2, vec![2])]);
    let p = plan(&shelf, &live, 3, 180, None, false, 10).unwrap();
    assert_eq!(p.gone, [1]);
    assert!(p.thin.is_empty());
    let p = plan(&shelf, &live, 4, 160, None, false, 10).unwrap();
    assert!(p.gone.is_empty());
    assert_eq!(p.thin.len(), 4);
    for (_, drops) in p.thin {
        assert_eq!(drops, [2, 4]);
    }
}

#[test]
fn protect_the_returning_conversation() {
    let shelf = [candidate(1)];
    let live = candidate(2);
    assert!(plan(&shelf, &live, 2, 99, Some(1), true, 10).is_none());
    assert!(plan(&shelf, &live, 2, 39, None, false, 10).is_none());
    for (stays, budget) in [(true, 100), (false, 40)] {
        let p = plan(&shelf, &live, 2, budget, Some(1), stays, 10).unwrap();
        assert!(p.gone.is_empty());
        assert_eq!(p.thin, [(1, vec![2, 4])]);
    }
}

#[test]
fn byte_boundaries_and_host_plane_ownership() {
    // At most one handed sequence on the shelf, independent of byte capacity.
    for source in [false, true] {
        let shelf = [Entry {
            bytes: 90,
            ..e(1, 1, source)
        }];
        for incoming in [false, true] {
            for stays in [false, true] {
                let need = if stays { 130 } else { 40 };
                for cap in [need - 1, need, need + 1] {
                    let result = victims(&shelf, 2, cap, 40, Some(1), stays, incoming);
                    assert_eq!(
                        result.is_some(),
                        cap >= need && !(stays && source && incoming)
                    );
                    assert_eq!(
                        victims(&shelf, 1, cap, 40, Some(1), stays, incoming).is_some(),
                        !stays && cap >= need
                    );
                }
            }
        }
    }
}

#[test]
fn shelf_floor_includes_protected_checkpoint_before_refusal() {
    // At 90,027 fed tokens the 1 GiB cap is already smaller than the KV
    // payload. The diagnostic must still include the pin as well as the end.
    let slot = 66_213_888;
    let base = 1_141_899_264 + 90_027 * 4;
    let c = Candidate::new(
        base + 3 * slot,
        90_027,
        1,
        false,
        false,
        vec![2048, 8192, 90027],
        &[2048],
    );
    let floor = c.minimum(slot).bytes;
    assert_eq!(floor, 1_274_687_148);
    for cap in [floor - 1, floor, floor + 1] {
        assert_eq!(
            plan(&[], &c, 3, cap, None, false, slot).is_some(),
            cap >= floor
        );
    }
}

#[test]
fn spread_thinning_drops_evenly_across_the_session() {
    // 10 checkpoints at 1024-token spacing; keep newest, drop 4. Min-gap would cluster in
    // the dense tail; spread picks evenly across the length (indices j*n/k into [0..n)).
    let l: Vec<u32> = (1..=10).map(|i| i * 1024).collect();
    let drop = checkpoint_victims_spread(&l, 4);
    assert_eq!(drop, vec![1024, 3072, 5120, 7168]);
    // The newest checkpoint is never dropped.
    assert!(!drop.contains(&10240));
    // k == n drops all but the newest; k == 0 drops nothing.
    assert_eq!(checkpoint_victims_spread(&l, 9).len(), 9);
    assert!(checkpoint_victims_spread(&l, 0).is_empty());
}

#[test]
fn retention_cap_exempts_small_sessions() {
    // Under 64k every checkpoint is kept regardless of the configured cap: small
    // entries park cheaply and never cause the saturation the cap exists for.
    assert_eq!(retention_cap(4096, Some(8)), CKPT_SLOTS);
    assert_eq!(retention_cap(65535, Some(8)), CKPT_SLOTS);
    // At/over 64k the configured cap applies (None = no cap beyond the slot limit).
    assert_eq!(retention_cap(65536, Some(8)), 8);
    assert_eq!(retention_cap(200000, Some(8)), 8);
    assert_eq!(retention_cap(200000, None), CKPT_SLOTS);
}
