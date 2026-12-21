//! HS2. Isolate copying from prompt processing, then include restore and ring refill.
use super::*;
use std::time::Instant;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Placeholder token IDs for parks in these tests (cells are seeded
/// directly); dedup may hit on the dummy hash but the byte-verify in
/// `fill_pages` demotes mismatches to copies.
fn dummy_seq(len: u32) -> Vec<u32> {
    vec![7; len as usize]
}

fn roofs(g: &Gpu, n: usize) {
    g.check_budget(Heap::Host, 3 * n as u64, HOST_KEEP).unwrap();
    let src = vec![0x51u8; n];
    let mut dst = vec![0x42u8; n];
    let dev = g.buffer(Heap::Device, n as u64).unwrap();
    let mut st = gpu::Staging::new(g, 64 << 20).unwrap();
    for round in 0..4 {
        let t = Instant::now();
        dst.copy_from_slice(std::hint::black_box(&src));
        std::hint::black_box(&dst);
        let host = ms(t);
        let t = Instant::now();
        std::thread::scope(|s| {
            let chunk = n.div_ceil(4);
            for (d, a) in dst.chunks_mut(chunk).zip(src.chunks(chunk)) {
                s.spawn(move || d.copy_from_slice(a));
            }
        });
        std::hint::black_box(&dst);
        let four = ms(t);
        let t = Instant::now();
        st.upload(g, &dev, 0, &src).unwrap();
        st.flush(g).unwrap();
        let up = ms(t);
        dst.fill(0);
        let t = Instant::now();
        g.download(&dev, 0, &mut dst).unwrap();
        let down = ms(t);
        assert!(src == dst);
        println!("ROOF {n} {round} {host:.3} {four:.3} {up:.3} {down:.3}");
    }
    st.destroy(g);
    g.free(dev);
}

// Both sequences have a fully mirrored history. Seed each plane and pooled key
// range with a distinct word. The first refill must overwrite the other ring.
fn seed(d: &mut Decoder, len: u32, tag: u32) {
    d.reset().unwrap();
    let c = d.cache_layout();
    let cells = u64::from(len) * AttnCache::cell_bytes(true);
    d.gpu
        .once(|r| {
            for (i, (host, card)) in d.hosts.iter().zip(&d.caches).enumerate() {
                let v = tag + 4 * i as u32;
                r.fill(host, c.hk(), cells, v);
                r.fill(host, c.hv(), cells, v + 1);
                r.fill(card, c.pooled(), u64::from(len) * 64, v + 2);
            }
        })
        .unwrap();
    d.tier_replaced(len);
    refill(d, len);
    d.h_src = HSrc::Lost;
    d.checkpoint(len, None).unwrap();
}

fn refill(d: &mut Decoder, len: u32) {
    for group in [tier::TRUNK, tier::MTP] {
        d.tier_before(group, len, 1).unwrap();
    }
}

fn verify(d: &mut Decoder, p: &mut Parked, tag: u32) {
    use std::hash::Hasher;
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    let cb = AttnCache::cell_bytes(true) as usize;
    let n = d.caches.len();
    for i in 0..n {
        let v = tag + 4 * i as u32;
        for (pg, &id) in p.pages.iter().enumerate() {
            let a = pg as u32 * pages::PAGE_CELLS;
            let b = (a + pages::PAGE_CELLS).min(p.len);
            let klen = (b - a) as usize * cb;
            let plen = ((b.div_ceil(4) - a / 4) * 256) as usize;
            // SAFETY: the park has completed and the caller owns the parked buffers.
            let buf = unsafe { d.page_store[id].bufs[i].bytes_mut() };
            assert_eq!(buf.len(), 2 * klen + plen);
            for (part, word) in [
                (&buf[..klen], v),
                (&buf[klen..2 * klen], v + 1),
                (&buf[2 * klen..], v + 2),
            ] {
                assert!(
                    part.as_chunks::<4>()
                        .0
                        .iter()
                        .all(|w| *w == word.to_ne_bytes())
                );
                hash.write(part);
            }
        }
    }
    println!("CHECK {} {tag} {:016x}", p.len, hash.finish());
}

fn switches(d: &mut Decoder, len: u32) {
    seed(d, len, 100);
    let t = Instant::now();
    let mut next = d.park(len, &dummy_seq(len)).unwrap();
    println!(
        "FIRST {len} {:.3} spare_mib={}",
        ms(t),
        d.host_spare_bytes() >> 20
    );
    verify(d, &mut next, 100);
    seed(d, len, 200);
    for round in 0..8 {
        let start = Instant::now();
        let mut parked = d.park(len, &dummy_seq(len)).unwrap();
        let park = ms(start);
        let t = Instant::now();
        d.unpark(next).unwrap();
        let unpark = ms(t);
        let t = Instant::now();
        d.restore(len).unwrap();
        let restore = ms(t);
        let t = Instant::now();
        refill(d, len);
        let fill = ms(t);
        let total = ms(start);
        println!(
            "SWITCH {len} {round} {} {park:.3} {unpark:.3} {restore:.3} {fill:.3} {total:.3}",
            d.park_payload(len)
        );
        if round >= 6 {
            verify(d, &mut parked, if round == 6 { 200 } else { 100 });
        }
        next = parked;
    }
    d.unpark_drop(next);
    {
        let m = d.host_cache_memory();
        let packed = d.park_payload(len);
        assert_eq!(m.spare_kv_bytes, packed);
        // A smaller cap must release the idle set without losing a checkpoint.
        let before = d.checkpoints();
        d.set_host_cache_budget(Some(m.total_bytes - packed))
            .unwrap();
        assert_eq!(d.host_cache_memory().total_bytes, m.total_bytes - packed);
        assert_eq!(d.checkpoints(), before);
        d.set_host_cache_budget(m.budget_bytes).unwrap();
    }
}

// Exercise the split between an unchanged prefix and a dirty suffix,
// including a draft write made while taking the end checkpoint.
fn partial_rewrite(d: &mut Decoder, grow: u32) {
    let len = 4096;
    let old = len - grow;
    seed(d, old, 100);
    let p = d.park(old, &dummy_seq(old)).unwrap();
    d.unpark(p).unwrap();
    d.restore(old).unwrap();
    let cut = old - 3;
    let cell = AttnCache::cell_bytes(true);
    let c = d.cache_layout();
    let i = d.caches.len() - 1;
    let p = d
        .park_with(len, &dummy_seq(len), |dec| {
            dec.tier_before(tier::MTP, cut, len - cut)?;
            let last = dec.caches.last().unwrap();
            dec.gpu.once(|r| {
                for offset in [c.k(), c.v()] {
                    r.fill(
                        last,
                        offset + u64::from(cut) * cell,
                        u64::from(len - cut) * cell,
                        999,
                    );
                }
            })
        })
        .unwrap();
    // The dirty cells [cut, len) sit in the last page of the last cache.
    let pg = p.pages.len() - 1;
    let base = pg as u32 * pages::PAGE_CELLS;
    let id = p.pages[pg];
    // SAFETY: the park has completed and the test owns the payload.
    let kv = unsafe { d.page_store[id].bufs[i].bytes_mut() };
    for (plane, offset) in [0, u64::from(pages::PAGE_CELLS) * cell]
        .into_iter()
        .enumerate()
    {
        for t in [cut - 1, cut, len - 1] {
            let at = (offset + u64::from(t - base) * cell) as usize;
            let expected = if t < cut {
                100 + 4 * i as u32 + plane as u32
            } else {
                999
            };
            assert_eq!(kv[at..at + 4], expected.to_ne_bytes());
        }
    }
    d.unpark_drop(p);
}

/// Seed like `seed` but with two word tags split at `diverge` cells:
/// prefix cells carry `tag_pre`, the rest `tag_suf` (per-cache offsets as in
/// `seed`). Token sequences for dedup must match this split via `seq_split`.
fn seed_range(d: &mut Decoder, len: u32, tag_pre: u32, diverge: u32, tag_suf: u32) {
    d.reset().unwrap();
    let c = d.cache_layout();
    let cb = AttnCache::cell_bytes(true);
    let pre = u64::from(diverge) * cb;
    let cells = u64::from(len) * cb;
    d.gpu
        .once(|r| {
            for (i, (host, card)) in d.hosts.iter().zip(&d.caches).enumerate() {
                let vp = tag_pre + 4 * i as u32;
                let vs = tag_suf + 4 * i as u32;
                r.fill(host, c.hk(), pre, vp);
                r.fill(host, c.hk() + pre, cells - pre, vs);
                r.fill(host, c.hv(), pre, vp + 1);
                r.fill(host, c.hv() + pre, cells - pre, vs + 1);
                r.fill(card, c.pooled(), u64::from(diverge) * 64, vp + 2);
                r.fill(
                    card,
                    c.pooled() + u64::from(diverge) * 64,
                    u64::from(len - diverge) * 64,
                    vs + 2,
                );
            }
        })
        .unwrap();
    d.tier_replaced(len);
    refill(d, len);
    d.h_src = HSrc::Lost;
    d.checkpoint(len, None).unwrap();
}

fn seq_split(len: u32, diverge: u32, pre: u32, suf: u32) -> Vec<u32> {
    (0..len)
        .map(|t| if t < diverge { pre } else { suf })
        .collect()
}

/// Payload check for `seed_range` parks: K/V words switch tag at `diverge`
/// cells, pooled words switch at the block containing `diverge`.
fn verify_parts(d: &mut Decoder, p: &mut Parked, tag_pre: u32, tag_suf: u32, diverge: u32) {
    let cb = AttnCache::cell_bytes(true) as usize;
    let n = d.caches.len();
    for i in 0..n {
        let vp = tag_pre + 4 * i as u32;
        let vs = tag_suf + 4 * i as u32;
        for (pg, &id) in p.pages.iter().enumerate() {
            let a = pg as u32 * pages::PAGE_CELLS;
            let b = (a + pages::PAGE_CELLS).min(p.len);
            let klen = (b - a) as usize * cb;
            let plen = ((b.div_ceil(4) - a / 4) * 256) as usize;
            // SAFETY: the park has completed and the caller owns the payload.
            let buf = unsafe { d.page_store[id].bufs[i].bytes_mut() };
            assert_eq!(buf.len(), 2 * klen + plen);
            for (seg, base) in [(&buf[..klen], 0u32), (&buf[klen..2 * klen], 1)] {
                for (j, w) in seg.as_chunks::<4>().0.iter().enumerate() {
                    let t = a + (j * 4 / cb) as u32;
                    let word = (if t < diverge { vp } else { vs }) + base;
                    assert_eq!(*w, word.to_ne_bytes(), "cache {i} page {pg} cell {t}");
                }
            }
            for (j, w) in buf[2 * klen..].as_chunks::<4>().0.iter().enumerate() {
                let blk = a / 4 + (j / 64) as u32;
                let word = (if blk * 4 < diverge { vp } else { vs }) + 2;
                assert_eq!(
                    *w,
                    word.to_ne_bytes(),
                    "cache {i} page {pg} pooled block {blk}"
                );
            }
            let _ = plen;
        }
    }
}

#[test]
#[ignore = "HS2, needs the GPU and model"]
fn shared_prefix_survival() {
    if !crate::gpu_test_room() {
        return;
    }
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&g, &w.model, 1 << 30).unwrap();
    let mut d = Decoder::with_kv(
        &g,
        &dw,
        262144,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
    )
    .unwrap();
    d.set_host_cache_budget(Some(12 << 30)).unwrap();
    let len = 8192;
    let div = 4096;
    let seq_a = seq_split(len, div, 7, 8);
    let seq_b = seq_split(len, div, 7, 9);
    seed_range(&mut d, len, 100, div, 200);
    let mut pa = d.park(len, &seq_a).unwrap();
    assert_eq!(pa.shared_pages, 0);
    verify_parts(&mut d, &mut pa, 100, 200, div);
    seed_range(&mut d, len, 100, div, 300);
    let mut pb = d.park(len, &seq_b).unwrap();
    // Pages fully inside the shared prefix hit; the straddle/suffix pages miss.
    assert_eq!(pb.shared_pages, (div / pages::PAGE_CELLS));
    assert!(d.page_stats.hits >= (div / pages::PAGE_CELLS) as u64);
    verify_parts(&mut d, &mut pb, 100, 300, div);
    // Evict B: A's shared pages lose a reference but stay alive and intact.
    d.unpark_drop(pb);
    verify_parts(&mut d, &mut pa, 100, 200, div);
    d.unpark(pa).unwrap();
    d.restore(len).unwrap();
    d.destroy();
    dw.free(&g);
}

#[test]
#[ignore = "HS2, needs the GPU and model"]
fn resident_skip_identity() {
    if !crate::gpu_test_room() {
        return;
    }
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&g, &w.model, 1 << 30).unwrap();
    let mut d = Decoder::with_kv(
        &g,
        &dw,
        262144,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
    )
    .unwrap();
    d.set_host_cache_budget(Some(12 << 30)).unwrap();
    let len = 8192;
    let div = 4096;
    let seq_a = seq_split(len, div, 7, 8);
    let seq_b = seq_split(len, div, 7, 9);
    seed_range(&mut d, len, 100, div, 200);
    let pa = d.park(len, &seq_a).unwrap();
    seed_range(&mut d, len, 100, div, 300);
    let pb = d.park(len, &seq_b).unwrap();
    // Materialize B (seats B's page ids), re-park B (all hits: its own
    // pages are in the store), then switch back to A: the shared prefix
    // pages are already seated and must be skipped, suffix pages copied.
    d.unpark(pb).unwrap();
    d.restore(len).unwrap();
    let mut pb = d.park(len, &seq_b).unwrap();
    assert_eq!(pb.shared_pages, (len / pages::PAGE_CELLS));
    d.unpark(pa).unwrap();
    d.restore(len).unwrap();
    assert!(d.page_stats.skips >= (div / pages::PAGE_CELLS) as u64);
    assert!(d.page_stats.branch_skips >= 1);
    // Device ring prefix now holds A's bytes: shared region still the
    // seeded pattern (tag 100), divergent suffix is A's (tag 200).
    let c = d.cache_layout();
    let mut first = [0u8; 8];
    d.gpu.download(&d.caches[0], c.k(), &mut first).unwrap();
    assert_eq!(first[..4], 100u32.to_ne_bytes());
    let mut last = [0u8; 4];
    let at = c.k() + u64::from(len - 1) * AttnCache::cell_bytes(true);
    d.gpu.download(&d.caches[0], at, &mut last).unwrap();
    assert_eq!(last, 200u32.to_ne_bytes());
    verify_parts(&mut d, &mut pb, 100, 300, div);
    d.destroy();
    dw.free(&g);
}

#[test]
#[ignore = "HS2, needs the GPU and model"]
fn branch_mid_interval() {
    if !crate::gpu_test_room() {
        return;
    }
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&g, &w.model, 1 << 30).unwrap();
    let mut d = Decoder::with_kv(
        &g,
        &dw,
        262144,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
    )
    .unwrap();
    d.set_host_cache_budget(Some(12 << 30)).unwrap();
    let len = 8192;
    seed(&mut d, len, 100); // checkpoint at len
    // Synthetic: checkpoint slots snapshot the (identical) state buffers,
    // so a slot at 4096 taken now is a valid branch base for this test.
    d.checkpoint(4096, None).unwrap();
    let seq = dummy_seq(len);
    let mut p = d.park(len, &seq).unwrap();
    verify(&mut d, &mut p, 100);
    // Branch at 6000: not a checkpoint-interval boundary. Restore the
    // 4096 slot, take an explicit checkpoint at the branch point, park.
    d.restore_from(&p, 4096).unwrap();
    d.checkpoint(6000, None).unwrap();
    let mut pb = d.park(6000, &dummy_seq(6000)).unwrap();
    verify(&mut d, &mut pb, 100);
    d.unpark(pb).unwrap();
    d.restore(6000).unwrap();
    let c = d.cache_layout();
    let mut first = [0u8; 4];
    d.gpu.download(&d.caches[0], c.k(), &mut first).unwrap();
    assert_eq!(first, 100u32.to_ne_bytes());
    d.unpark_drop(p);
    d.destroy();
    dw.free(&g);
}

#[test]
#[ignore = "HS2, needs the GPU and model"]
fn lru_reclaim() {
    if !crate::gpu_test_room() {
        return;
    }
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&g, &w.model, 1 << 30).unwrap();
    let mut d = Decoder::with_kv(
        &g,
        &dw,
        262144,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
    )
    .unwrap();
    d.set_host_cache_budget(Some(12 << 30)).unwrap();
    let len = 4096;
    for (tag, tok) in [(100u32, 11u32), (200, 22), (300, 33)] {
        seed(&mut d, len, tag);
        let seq = vec![tok; len as usize];
        let p = d.park(len, &seq).unwrap();
        d.unpark_drop(p);
    }
    // Touch the middle entry last (hit), making the first the coldest.
    seed(&mut d, len, 200);
    let seq22 = vec![22; len as usize];
    let p22 = d.park(len, &seq22).unwrap();
    assert_eq!(p22.shared_pages, (len / pages::PAGE_CELLS));
    d.unpark_drop(p22);
    // Reclaim one session's worth: the coldest (tok 11) goes first.
    let payload = d.park_payload(len);
    let freed = d.reclaim_pages(payload);
    assert!(freed >= payload, "freed {freed} < payload {payload}");
    seed(&mut d, len, 200);
    let p22b = d.park(len, &seq22).unwrap();
    assert_eq!(p22b.shared_pages, (len / pages::PAGE_CELLS));
    d.unpark_drop(p22b);
    seed(&mut d, len, 100);
    let p11 = d.park(len, &vec![11; len as usize]).unwrap();
    assert_eq!(p11.shared_pages, 0);
    d.unpark_drop(p11);
    d.destroy();
    dw.free(&g);
}

#[test]
#[ignore = "HS2, needs the GPU and model"]
fn whole_tree_eviction() {
    if !crate::gpu_test_room() {
        return;
    }
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&g, &w.model, 1 << 30).unwrap();
    let mut d = Decoder::with_kv(
        &g,
        &dw,
        262144,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
    )
    .unwrap();
    d.set_host_cache_budget(Some(12 << 30)).unwrap();
    let len = 8192;
    let div = 4096;
    let seq_a = seq_split(len, div, 7, 8);
    let seq_b = seq_split(len, div, 7, 9);
    let seq_c = seq_split(len, div, 7, 10);
    seed_range(&mut d, len, 100, div, 200);
    let mut pa = d.park(len, &seq_a).unwrap();
    seed_range(&mut d, len, 100, div, 300);
    let mut pb = d.park(len, &seq_b).unwrap();
    seed_range(&mut d, len, 100, div, 400);
    let mut pc = d.park(len, &seq_c).unwrap();
    assert_eq!(pa.shared_pages, 0);
    assert_eq!(pb.shared_pages, (div / pages::PAGE_CELLS));
    assert_eq!(pc.shared_pages, (div / pages::PAGE_CELLS));
    verify_parts(&mut d, &mut pa, 100, 200, div);
    verify_parts(&mut d, &mut pb, 100, 300, div);
    verify_parts(&mut d, &mut pc, 100, 400, div);
    // Evict two of the three sharers: the survivor's pages stay intact.
    d.unpark_drop(pa);
    d.unpark_drop(pb);
    verify_parts(&mut d, &mut pc, 100, 400, div);
    // Evict the last sharer and reclaim: the whole shared tree is freed.
    d.unpark_drop(pc);
    let payload = d.park_payload(len);
    let freed = d.reclaim_pages(u64::MAX);
    assert!(freed >= payload, "freed {freed} < payload {payload}");
    assert_eq!(d.page_free_bytes(), 0);
    // Re-parking the same content is a full miss with correct bytes.
    seed_range(&mut d, len, 100, div, 200);
    let mut pa2 = d.park(len, &seq_a).unwrap();
    assert_eq!(pa2.shared_pages, 0);
    verify_parts(&mut d, &mut pa2, 100, 200, div);
    d.unpark_drop(pa2);
    d.destroy();
    dw.free(&g);
}

#[test]
#[ignore = "HS2, needs the GPU and model"]
fn seated_invalidation() {
    if !crate::gpu_test_room() {
        return;
    }
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&g, &w.model, 1 << 30).unwrap();
    let mut d = Decoder::with_kv(
        &g,
        &dw,
        262144,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
    )
    .unwrap();
    d.set_host_cache_budget(Some(12 << 30)).unwrap();
    let len = 8192;
    let div = 4096;
    let seq_a = seq_split(len, div, 7, 8);
    let seq_b = seq_split(len, div, 7, 9);
    seed_range(&mut d, len, 100, div, 200);
    let pa = d.park(len, &seq_a).unwrap();
    seed_range(&mut d, len, 100, div, 300);
    let pb = d.park(len, &seq_b).unwrap();
    // Materialize B: its page ids become the seated set.
    d.unpark(pb).unwrap();
    d.restore(len).unwrap();
    assert_eq!(d.seated_pages.len(), (len / pages::PAGE_CELLS) as usize);
    assert!(d.seated_pages.iter().all(|&s| s != usize::MAX));
    // Re-park B (all hits), then drop every reference to the shared pages.
    let pb = d.park(len, &seq_b).unwrap();
    assert_eq!(pb.shared_pages, (len / pages::PAGE_CELLS));
    d.unpark_drop(pb);
    d.unpark_drop(pa);
    // Reclaim frees the seated entries' buffers: seated claims must be
    // invalidated (never a false skip against reused slots).
    let freed = d.reclaim_pages(u64::MAX);
    assert!(freed > 0);
    assert!(d.seated_pages.iter().all(|&s| s == usize::MAX));
    // Re-parking B's content is a full miss; bytes verify by payload check
    // after a later materialization round-trip via park + verify.
    seed_range(&mut d, len, 100, div, 300);
    let mut pb2 = d.park(len, &seq_b).unwrap();
    assert_eq!(pb2.shared_pages, 0);
    verify_parts(&mut d, &mut pb2, 100, 300, div);
    d.unpark_drop(pb2);
    d.destroy();
    dw.free(&g);
}

#[test]
#[ignore = "HS2, needs the GPU and model"]
fn park_switch() {
    if !crate::gpu_test_room() {
        return;
    }
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&g, &w.model, 1 << 30).unwrap();
    let mut d = Decoder::with_kv(
        &g,
        &dw,
        262144,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
    )
    .unwrap();
    assert_eq!(d.kv_hot(), Some(106496));
    d.set_host_cache_budget(Some(12 << 30)).unwrap();
    if std::env::var_os("HS2_SPARE").is_some() {
        let t = Instant::now();
        let size = AttnCache::host_bytes(d.ctx, true);
        d.cache_room(size * d.hosts.len() as u64, HOST_KEEP, false)
            .unwrap();
        for _ in 0..d.hosts.len() {
            let b = d.cache_buffer(size).unwrap();
            d.host_spare.push(b);
        }
        let alloc = ms(t);
        // SAFETY: fresh buffers, never submitted. Join before any decoder work.
        let spare: Vec<_> = d
            .host_spare
            .iter_mut()
            .map(|b| unsafe { b.bytes_mut() })
            .collect();
        std::thread::scope(|s| {
            s.spawn(|| {
                let locked = w.model.lock(&w.ple_table.t).is_ok();
                let t = Instant::now();
                for plane in spare {
                    for page in plane.chunks_mut(4096) {
                        page[0] = 0;
                    }
                }
                println!(
                    "SPARE alloc_ms={alloc:.3} touch_ms={:.3} locked={locked}",
                    ms(t)
                );
                if locked {
                    w.model.unlock(&w.ple_table.t).unwrap();
                }
            });
        });
    }
    for len in [32768, 65536, 102400, 131072] {
        if std::env::var_os("HS2_ROOF").is_some() {
            roofs(&g, d.park_payload(len) as usize);
        }
        switches(&mut d, len);
    }
    partial_rewrite(&mut d, 0);
    partial_rewrite(&mut d, 128);
    println!("CACHE peak_mib={}", d.host_cache_memory().peak_bytes >> 20);
    d.destroy();
    dw.free(&g);
}

/// Alternate two real 64K histories. Include the first draft and step in
/// the switch time. Readbacks and full payload checks are outside the timer.
#[test]
#[ignore = "HS2, needs the GPU, model and long250k"]
fn two_histories() {
    if !crate::gpu_test_room() {
        return;
    }
    use std::hash::{Hash, Hasher};
    const N: usize = 65536;
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode(&gguf::locate::prompt("long250k"), true);
    let g = Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&g, &w.model, 1 << 30).unwrap();
    let mut d = Decoder::with_kv(
        &g,
        &dw,
        262144,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
    )
    .unwrap();
    d.set_host_cache_budget(Some(12 << 30)).unwrap();
    assert_eq!(d.kv_hot(), Some(106496));
    let feed = |d: &mut Decoder, offset: usize| {
        d.reset().unwrap();
        let seq = &ids[offset..offset + N + 1];
        let rows = model::ple::rows_for_sequence(&w.cfg, seq);
        let chunk = pf_max() as usize;
        for pos in (0..N).step_by(chunk) {
            let end = (pos + chunk).min(N);
            let pl: Vec<f32> = rows[pos..end]
                .iter()
                .flat_map(|r| model::ple::embedding(&w, r))
                .collect();
            d.prefill(&seq[pos..end], pos as u32, &pl, true).unwrap();
        }
        d.checkpoint(N as u32, None).unwrap();
        (seq[N], model::ple::embedding(&w, &rows[N]).to_vec())
    };
    let step = |d: &mut Decoder, (token, pl): &(u32, Vec<f32>)| {
        d.draft(*token, N as u32, 2).unwrap();
        let drafts = [0, 1].map(|i| {
            let p = d.draft_out(i);
            (p.token, p.margin.to_bits())
        });
        d.step(*token, N as u32, pl, &SampleParams::greedy())
            .unwrap();
        drafts
    };
    let read = |d: &Decoder| {
        d.logits()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    let checksum = |d: &mut Decoder, p: &mut Parked| {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        // SAFETY: all GPU commands using these owned buffers have completed.
        for &id in &p.pages {
            for b in &mut d.page_store[id].bufs {
                h.write(unsafe { b.bytes_mut() });
            }
        }
        h.finish()
    };
    let a = feed(&mut d, 0);
    let want_a = (step(&mut d, &a), read(&d));
    let mut next = d.park(N as u32, &dummy_seq(N as u32)).unwrap();
    let mut hashes = [Some(checksum(&mut d, &mut next)), None];
    let b = feed(&mut d, N + 1);
    let want_b = (step(&mut d, &b), read(&d));
    let inputs = [a, b];
    let wants = [want_a, want_b];
    let mut h = std::collections::hash_map::DefaultHasher::new();
    wants.hash(&mut h);
    println!("OUTPUT {:016x}", h.finish());
    for i in 0..10 {
        let seat = i % 2;
        let t = Instant::now();
        let mut parked = d.park(N as u32, &dummy_seq(N as u32)).unwrap();
        let park = ms(t);
        d.unpark(next).unwrap();
        d.restore(N as u32).unwrap();
        let restored = ms(t);
        let drafts = step(&mut d, &inputs[seat]);
        let total = ms(t);
        assert_eq!(drafts, wants[seat].0);
        assert!(read(&d) == wants[seat].1);
        println!("REAL {i} {park:.3} {restored:.3} {total:.3}");
        if i == 0 || i >= 8 {
            let got = checksum(&mut d, &mut parked);
            assert_eq!(got, *hashes[1 - seat].get_or_insert(got));
            println!("PAYLOAD {} {got:016x}", 1 - seat);
        }
        next = parked;
    }
    d.unpark_drop(next);
    let m = d.host_cache_memory();
    assert_eq!(m.spare_kv_bytes, d.park_payload(N as u32));
    println!(
        "CACHE total={} peak={} spare={}",
        m.total_bytes, m.peak_bytes, m.spare_kv_bytes
    );
    // Reserve room for another full copy at the current cap. Only
    // the idle packed buffers should be reclaimed.
    d.set_host_cache_budget(Some(m.total_bytes)).unwrap();
    d.cache_room(m.spare_kv_bytes, HOST_KEEP, false).unwrap();
    let after = d.host_cache_memory();
    assert_eq!(after.spare_kv_bytes, 0);
    assert_eq!(after.total_bytes + m.spare_kv_bytes, m.total_bytes);
    assert_eq!(after.reclaimed_bytes, m.reclaimed_bytes + m.spare_kv_bytes);
    d.destroy();
    dw.free(&g);
}
