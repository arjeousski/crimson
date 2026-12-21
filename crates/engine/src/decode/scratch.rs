//! Layout of the per-step scratch.

use super::*;

impl Scratch {
    /// Allocates the scratch of a step over `cols` columns (every buffer `cols` times its size, the
    /// columns back to back) through `a`. The MTP buffers are left at 0.
    pub(super) fn alloc(
        ctx: u32,
        cols: u64,
        a: &mut dyn FnMut(u64) -> Result<u64>,
    ) -> Result<Scratch> {
        let mut a = |n: u64| a(cols * n);
        Self::layout(AttnScratch::bytes(ctx), false, &mut a).map(|(s, _)| s)
    }

    /// Keep the exact arena order. Only the resident decoder inserts the
    /// PLE window and MTP buffers between the candidates and HC scratch.
    pub(super) fn layout(
        ab: [u64; 11],
        resident: bool,
        a: &mut impl FnMut(u64) -> Result<u64>,
    ) -> Result<(Self, u64)> {
        let hb = HcFusedScratch::BYTES;
        let hcf = HcFusedScratch {
            part: a(hb[0])?,
            counter: a(hb[1])?,
            fin: a(hb[2])?,
        };
        let gb = GdnScratch::BYTES;
        let gdn = GdnScratch {
            qkvz: a(gb[0])?,
            ba: a(gb[1])?,
            qkv: a(gb[2])?,
            o: a(gb[3])?,
            y: a(gb[4])?,
        };
        let attn = AttnScratch {
            qf: a(ab[0])?,
            kf: a(ab[1])?,
            vf: a(ab[2])?,
            ikf: a(ab[3])?,
            iqf: a(ab[4])?,
            q: a(ab[5])?,
            iq: a(ab[6])?,
            score: a(ab[7])?,
            sel: a(ab[8])?,
            part: a(ab[9])?,
            o: a(ab[10])?,
        };
        let mb = MoeScratch::BYTES;
        let moe = MoeScratch {
            logits: a(mb[0])?,
            ids: a(mb[1])?,
            wts: a(mb[2])?,
            g: a(mb[3])?,
            u: a(mb[4])?,
            h: a(mb[5])?,
            ys: a(mb[6])?,
            sg: a(mb[7])?,
            su: a(mb[8])?,
            sh: a(mb[9])?,
            sy: a(mb[10])?,
            sgate: a(mb[11])?,
        };
        let mut window = 0;
        let s = Scratch {
            hcf,
            gdn,
            attn,
            moe,
            res: [a(8192 * 4)?, a(8192 * 4)?],
            mixed: a(2048 * 4)?,
            inj: [a(16)?, a(16)?],
            out: a(2048 * 4)?,
            ple: PleScratch {
                key: a(PleScratch::BYTES[0])?,
                value: a(PleScratch::BYTES[1])?,
            },
            logits: a(N_VOCAB as u64 * 4)?,
            cand: a(cand_bytes(N_VOCAB))?,
            m_res: if resident {
                window = a(WIN_BYTES)?;
                [a(8192 * 4)?, a(8192 * 4)?]
            } else {
                [0, 0]
            },
            m_cat: if resident { a(4 * 4096 * 4)? } else { 0 },
            hc: HcScratch {
                xn: a(HcScratch::BYTES[0])?,
                li: a(HcScratch::BYTES[1])?,
                lo: a(HcScratch::BYTES[2])?,
                g: a(HcScratch::BYTES[3])?,
            },
        };
        Ok((s, window))
    }
}

/// Total bytes of the wscratch arena that `Decoder::with_seqs` allocates before MoE pool sizing:
/// per-token verify-window buffers × MAX_COLS (256 B aligned), one GDN commit store per
/// non-attention layer, and the PLE store. Shared with `cardfit`'s slot prediction so the mirror
/// cannot drift from the allocator (P2.0b increment 3).
pub fn wscratch_bytes(ctx: u32) -> u64 {
    let mut total = 0u64;
    // Counting pass: the closure only sums what the real allocation would take.
    Scratch::alloc(ctx, MAX_COLS as u64, &mut |n| {
        total += n.next_multiple_of(256);
        Ok(0)
    })
    .expect("the counting pass cannot fail");
    let store_bytes: u64 = GdnStore::BYTES
        .iter()
        .map(|b| b.next_multiple_of(256))
        .sum();
    let n_gdn = (0..N_LAYER).filter(|&i| !is_attn(i)).count() as u64;
    total + n_gdn * store_bytes + STORE_BYTES
}

/// Device bytes of the per-layer GDN state arena (`with_seqs`: one `GdnState` per
/// non-attention layer, 256 B aligned). Shared with `cardfit`'s slot prediction so the mirror
/// cannot drift from the allocator.
pub fn gdn_state_bytes() -> u64 {
    let n_gdn = (0..N_LAYER).filter(|&i| !is_attn(i)).count() as u64;
    n_gdn * GdnState::BYTES.next_multiple_of(256)
}

#[test]
fn arena_order() {
    let mut sizes = vec![];
    let (s, win) = Scratch::layout(AttnScratch::bytes(4096), true, &mut |n| {
        sizes.push(n);
        Ok(sizes.len() as u64)
    })
    .unwrap();
    assert_eq!(win, s.cand + 1);
    assert_eq!(s.m_res, [win + 1, win + 2]);
    assert_eq!((s.m_cat, s.hc.xn), (win + 3, win + 4));
    assert_eq!(
        &sizes[win as usize - 1..win as usize + 3],
        &[WIN_BYTES, 32768, 32768, 65536]
    );
    sizes.drain(win as usize - 1..win as usize + 3);
    let mut columns = vec![];
    let tmp = Scratch::alloc(4096, 2, &mut |n| {
        columns.push(n);
        Ok(columns.len() as u64)
    })
    .unwrap();
    assert_eq!(tmp.m_res, [0; 2]);
    assert_eq!(tmp.m_cat, 0);
    assert_eq!(columns, sizes.iter().map(|n| 2 * n).collect::<Vec<_>>());
}
