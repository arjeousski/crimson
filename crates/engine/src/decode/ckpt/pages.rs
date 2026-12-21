//! XT82 Phase 3 Step 2a/4: paged-shelf storage (the only park format) with
//! prefix dedup. A park's payload is stored as fixed `PAGE_CELLS`-cell pages
//! (`pages[p][cache]`: K page, V page, pooled slice) in a shared, refcounted
//! store keyed by (page start, token hash): identical token ranges at
//! identical offsets produce identical KV, so each unique page-set is stored
//! once and referenced by every parked entry containing it. Handed parks
//! copy cells from the host planes into pages (planes become spare).
//! Host-side only: the decoder's active planes stay linear and no kernel
//! addressing changes. `restore_pages` also skips pages already resident
//! on the device from a sharing predecessor (`seated_pages`).

use super::*;

/// Paged-shelf page size in cells: one mirror grain.
pub(crate) const PAGE_CELLS: u32 = 1024;

/// Cumulative page-store statistics (surfaced via `host_cache_memory`):
/// verified dedup hits and copied pages at park, resident-prefix skips and
/// shared traversals at restore.
#[derive(Clone, Copy, Default, Debug)]
pub struct PageStats {
    /// Pages satisfied from the store without copying (verified hits).
    pub hits: u64,
    /// Pages copied device→store at park.
    pub copies: u64,
    /// Pages skipped at restore (already resident from a sharing predecessor).
    pub skips: u64,
    /// Restores that took at least one resident skip (prefix switches).
    pub branch_skips: u64,
    /// Restored pages whose store entry is referenced by >1 parked entry.
    pub shared_traversals: u64,
}

/// One unique page-set in the store: the 12 caches' buffers for one
/// 1024-cell range, plus how many parked entries reference it.
pub struct PageEntry {
    pub bufs: Vec<Buffer>,
    pub refs: u32,
    pub key: (u32, u64),
    /// Last park/restore touch (decoder store tick); reclaim order key.
    pub last_used: u64,
}

/// FNV-1a 64 over token IDs (identity only; hits are byte-verified).
pub(super) fn token_hash(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Cell ranges `[a, b)` of the pages holding `len` cells.
pub(super) fn page_ranges(len: u32) -> Vec<(u32, u32)> {
    (0..len)
        .step_by(PAGE_CELLS as usize)
        .map(|a| (a, (a + PAGE_CELLS).min(len)))
        .collect()
}

/// Per-page park plan: a pre-existing store entry (byte-verify before the
/// copy is skipped) or a fresh entry to fill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PagePlan {
    Hit(usize),
    Fill(usize),
    Miss,
}

/// Pure hash-index lookup: for each page of `seq[..len]`, the first indexed
/// entry that still holds buffers, or a miss. `occupied[id]` says whether
/// entry `id` currently holds buffers. Separated from the store so the
/// planning logic is unit-testable without a GPU.
pub(super) fn plan_with_index(
    index: &std::collections::HashMap<(u32, u64), Vec<usize>>,
    occupied: &[bool],
    len: u32,
    seq: &[u32],
) -> Vec<PagePlan> {
    debug_assert!(seq.len() >= len as usize);
    page_ranges(len)
        .iter()
        .map(|&(a, b)| {
            let key = (a, token_hash(&seq[a as usize..b as usize]));
            match index.get(&key) {
                Some(ids) => ids
                    .iter()
                    .copied()
                    .find(|&id| occupied.get(id).copied().unwrap_or(false))
                    .map_or(PagePlan::Miss, PagePlan::Hit),
                None => PagePlan::Miss,
            }
        })
        .collect()
}

/// Pure reclaim ordering: ids of free entries (`refs == 0`, `bytes > 0`)
/// coldest-first (`last_used` ascending) until `need` bytes are covered.
pub(super) fn reclaim_order(meta: &[(u32, u64, u64)], need: u64) -> Vec<usize> {
    let mut free: Vec<usize> = meta
        .iter()
        .enumerate()
        .filter(|&(_, e)| e.0 == 0 && e.2 > 0)
        .map(|(id, _)| id)
        .collect();
    free.sort_by_key(|&id| meta[id].1);
    let mut freed = 0u64;
    let mut out = Vec::new();
    for id in free {
        if freed >= need {
            break;
        }
        freed += meta[id].2;
        out.push(id);
    }
    out
}

/// Pure resident-skip mask: page `pi` may be skipped iff its incoming entry
/// is the seated one and the page lies within device coverage. The coverage
/// bound uses `len` (the restore extent), not the parked page's full end, so a
/// prefix restore (`len < parked len`) skips the final partial page once its
/// needed tokens `[a, len)` are covered.
pub(super) fn skip_mask(seated: &[usize], incoming: &[usize], covered: u32, len: u32) -> Vec<bool> {
    page_ranges(len)
        .iter()
        .enumerate()
        .map(|(pi, &(_a, b))| b <= covered && seated.get(pi) == incoming.get(pi))
        .collect()
}

impl<'g> Decoder<'g> {
    fn page_key(&self, seq: &[u32], a: u32, b: u32) -> (u32, u64) {
        (a, token_hash(&seq[a as usize..b as usize]))
    }

    fn page_size(&self, a: u32, b: u32) -> u64 {
        let cb = AttnCache::cell_bytes(self.kv_q8);
        2 * u64::from(b - a) * cb + u64::from(b.div_ceil(4) - a / 4) * 256
    }

    /// Hash-index lookup per page (no verification, no refcount changes).
    pub(super) fn plan_pages(&self, len: u32, seq: &[u32]) -> Vec<PagePlan> {
        let occupied: Vec<bool> = self.page_store.iter().map(|e| !e.bufs.is_empty()).collect();
        plan_with_index(&self.page_index, &occupied, len, seq)
    }

    /// XT85-#2: current `(refs, buffer bytes)` of a page-store entry. Victim planning
    /// must credit only pages whose eviction drops refs to 0 — shared pages free
    /// nothing while another referrer lives (the physical charge lives in the store's
    /// allocations, not per entry; hash-hits carry no new charge).
    pub(crate) fn page_ref_size(&self, id: usize) -> Option<(u32, u64)> {
        self.page_store
            .get(id)
            .map(|e| (e.refs, e.bufs.iter().map(|b| b.size).sum()))
    }

    /// Bytes of `seq[..len]`'s pages already in the store (hash hits) — the
    /// marginal-charge estimate for `plan_park`.
    pub(crate) fn page_hit_bytes(&self, len: u32, seq: &[u32]) -> u64 {
        self.plan_pages(len, seq)
            .iter()
            .map(|plan| match plan {
                PagePlan::Hit(id) => self.page_store[*id].bufs.iter().map(|b| b.size).sum(),
                _ => 0,
            })
            .sum()
    }

    /// Bytes held by free store entries (refs == 0, buffers retained).
    pub(crate) fn page_free_bytes(&self) -> u64 {
        self.page_store
            .iter()
            .filter(|e| e.refs == 0)
            .flat_map(|e| e.bufs.iter())
            .map(|b| b.size)
            .sum()
    }

    fn index_insert(&mut self, id: usize) {
        let key = self.page_store[id].key;
        self.page_index.entry(key).or_default().push(id);
    }

    fn index_remove(&mut self, id: usize) {
        let key = self.page_store[id].key;
        if let Some(ids) = self.page_index.get_mut(&key) {
            ids.retain(|&x| x != id);
            if ids.is_empty() {
                self.page_index.remove(&key);
            }
        }
    }

    /// A new (or reused free) entry holding `n` buffers of `size` each,
    /// indexed under `key` with refcount 1. On allocation failure every
    /// partial buffer is freed and the error propagates.
    fn store_new_entry(&mut self, size: u64, key: (u32, u64)) -> Result<usize> {
        let n = self.caches.len();
        if let Some(id) = self
            .page_store
            .iter()
            .position(|e| e.refs == 0 && e.bufs.len() == n && e.bufs[0].size == size)
        {
            self.index_remove(id);
            let e = &mut self.page_store[id];
            e.refs = 1;
            e.key = key;
            e.last_used = self.store_tick;
            self.index_insert(id);
            return Ok(id);
        }
        // Reuse a reclaimed tombstone slot (empty bufs) before growing the
        // store vec — `seated_pages` is invalidated at reclaim, so a reused
        // id can never false-match a stale seated claim.
        if let Some(id) = self
            .page_store
            .iter()
            .position(|e| e.refs == 0 && e.bufs.is_empty())
        {
            self.index_remove(id);
            let mut bufs = Vec::with_capacity(n);
            for _ in 0..n {
                match self.cache_buffer(size) {
                    Ok(b) => bufs.push(b),
                    Err(e) => {
                        for b in bufs {
                            self.free_cache(b);
                        }
                        return Err(e);
                    }
                }
            }
            let e = &mut self.page_store[id];
            e.bufs = bufs;
            e.refs = 1;
            e.key = key;
            e.last_used = self.store_tick;
            self.index_insert(id);
            return Ok(id);
        }
        let mut bufs = Vec::with_capacity(n);
        for _ in 0..n {
            match self.cache_buffer(size) {
                Ok(b) => bufs.push(b),
                Err(e) => {
                    for b in bufs {
                        self.free_cache(b);
                    }
                    return Err(e);
                }
            }
        }
        let id = self.page_store.len();
        self.page_store.push(PageEntry {
            bufs,
            refs: 1,
            key,
            last_used: self.store_tick,
        });
        self.index_insert(id);
        Ok(id)
    }

    /// Takes the plan: hits get refcount++, misses allocate (or reuse) a
    /// store entry and become `Fill`. Returns entry ids in page order. On
    /// error every refcount taken in this call is released (buffers stay
    /// in the store as free entries).
    pub(super) fn take_pages(
        &mut self,
        len: u32,
        seq: &[u32],
        plans: &mut [PagePlan],
    ) -> Result<Vec<usize>> {
        self.store_tick += 1;
        let mut ids: Vec<usize> = Vec::with_capacity(plans.len());
        let mut taken: Vec<usize> = Vec::new();
        for (pi, plan) in plans.iter_mut().enumerate() {
            let a = pi as u32 * PAGE_CELLS;
            let b = (a + PAGE_CELLS).min(len);
            let id = match *plan {
                PagePlan::Hit(id) => {
                    self.page_store[id].refs += 1;
                    self.page_store[id].last_used = self.store_tick;
                    taken.push(id);
                    id
                }
                PagePlan::Miss => {
                    let key = self.page_key(seq, a, b);
                    match self.store_new_entry(self.page_size(a, b), key) {
                        Ok(id) => {
                            taken.push(id);
                            *plan = PagePlan::Fill(id);
                            id
                        }
                        Err(e) => {
                            for &tid in &taken {
                                self.page_store[tid].refs -= 1;
                            }
                            return Err(e);
                        }
                    }
                }
                PagePlan::Fill(_) => unreachable!("plan_pages produced a Fill"),
            };
            ids.push(id);
        }
        Ok(ids)
    }

    /// Releases one reference from each id (buffers stay in the store).
    pub(crate) fn release_page_ids(&mut self, ids: &[usize]) {
        for &id in ids {
            debug_assert!(self.page_store[id].refs > 0);
            self.page_store[id].refs -= 1;
        }
    }

    /// Frees whole free entries (refs == 0) coldest-first (by last touch)
    /// until at least `need` bytes are released or none remain; returns
    /// bytes freed. Entry slots keep their index positions (bufs cleared);
    /// index entries are removed.
    pub(crate) fn reclaim_pages(&mut self, need: u64) -> u64 {
        let mut freed = 0u64;
        let meta: Vec<(u32, u64, u64)> = self
            .page_store
            .iter()
            .map(|e| (e.refs, e.last_used, e.bufs.iter().map(|b| b.size).sum()))
            .collect();
        for id in reclaim_order(&meta, need) {
            self.index_remove(id);
            // Any seated claim on this entry is now false (its buffers are
            // gone; the slot may be reused for different content).
            for s in &mut self.seated_pages {
                if *s == id {
                    *s = usize::MAX;
                }
            }
            for b in std::mem::take(&mut self.page_store[id].bufs) {
                freed += b.size;
                self.free_cache(b);
            }
        }
        freed
    }

    /// Byte-verifies a hash-hit entry against the live source segment
    /// (first cache's K page): identical tokens must have produced
    /// identical cells; a mismatch demotes the hit to a fill.
    fn verify_hit(&mut self, id: usize, a: u32, b: u32, via_host: bool, tmp: &mut Vec<u8>) -> bool {
        // A shared/Hit page whose store entry was reclaimed (bufs freed, refs
        // back to 0) is stale: demote it to a fill rather than index empty bufs.
        // Mirrors restore_pages' validity invariant; fixes the pages.rs:358 panic.
        if self.page_store[id].bufs.len() != self.caches.len() {
            return false;
        }
        let c = self.cache_layout();
        let cb = AttnCache::cell_bytes(self.kv_q8);
        let klen = (u64::from(b - a) * cb) as usize;
        if via_host {
            // The host plane is mapped and coherent (tier_sync has run, no GPU work in
            // flight on it), and download() on a mapped source is just a memcpy into a
            // temporary - so compare in place against the live plane instead. Same bytes,
            // same result; skips the per-hit tmp allocation + copy.
            // SAFETY: plane and entry are both mapped host buffers, quiescent at verify time.
            let off = (c.hk() + u64::from(a) * cb) as usize;
            let plane = unsafe { self.hosts[0].bytes_mut() };
            let entry = unsafe { self.page_store[id].bufs[0].bytes_mut() };
            return match plane.get(off..off + klen) {
                Some(src) => src == &entry[..klen],
                None => false,
            };
        }
        let off = c.k() + u64::from(a) * cb;
        // Grow-only reuse of the caller's scratch buffer (one alloc serves all pages).
        if tmp.len() < klen {
            tmp.resize(klen, 0);
        }
        if self
            .gpu
            .download(&self.caches[0], off, &mut tmp[..klen])
            .is_err()
        {
            return false;
        }
        // SAFETY: store entries are idle at park time (no GPU work in
        // flight on them); host buffers are mapped.
        let entry = unsafe { self.page_store[id].bufs[0].bytes_mut() };
        tmp[..klen] == entry[..klen]
    }

    /// Fills every `Fill` page from the live sources and verifies every
    /// `Hit` page (demoting mismatches to fills). `ids` stays in sync with
    /// `plans`. Sources mirror the packed-copy path: host planes when the
    /// ring does not cover the prefix (`via_host`, after `tier_sync`),
    /// else the ring; pooled keys always from the ring's pooled plane.
    pub(super) fn fill_pages(
        &mut self,
        ids: &mut [usize],
        plans: &mut [PagePlan],
        len: u32,
        seq: &[u32],
        via_host: bool,
    ) -> Result<()> {
        let ranges = page_ranges(len);
        let mut jobs: Vec<(usize, usize)> = Vec::new(); // (range idx, entry id)
        let mut verified: u64 = 0;
        // Ring-path download scratch, reused across this call's Hit pages.
        let mut dl_tmp: Vec<u8> = Vec::new();
        for (pi, plan) in plans.iter_mut().enumerate() {
            let (a, b) = ranges[pi];
            match *plan {
                PagePlan::Hit(id) => {
                    if self.verify_hit(id, a, b, via_host, &mut dl_tmp) {
                        verified += 1;
                        continue;
                    }
                    // Allocate first, release the hit second: on failure the
                    // caller's cleanup releases each id exactly once.
                    let key = self.page_key(seq, a, b);
                    let nid = self.store_new_entry(self.page_size(a, b), key)?;
                    // A stale/reclaimed hit already has refs == 0 — don't underflow.
                    if self.page_store[id].refs > 0 {
                        self.page_store[id].refs -= 1;
                    }
                    ids[pi] = nid;
                    *plan = PagePlan::Fill(nid);
                    jobs.push((pi, nid));
                }
                PagePlan::Fill(id) => jobs.push((pi, id)),
                PagePlan::Miss => unreachable!("take_pages resolved every plan"),
            }
        }
        if jobs.is_empty() {
            self.page_stats.hits += verified;
            return Ok(());
        }
        let c = self.cache_layout();
        let cb = AttnCache::cell_bytes(self.kv_q8);
        // Pre-collect (src, src_off, dst, dst_off, len) copy tuples.
        let mut copies: Vec<(&Buffer, u64, &Buffer, u64, u64)> = Vec::new();
        for &(pi, id) in &jobs {
            let (a, b) = ranges[pi];
            let klen = u64::from(b - a) * cb;
            let plen = u64::from(b.div_ceil(4) - a / 4) * 256;
            for (i, dst) in self.page_store[id].bufs.iter().enumerate() {
                let (ks, ks_off, vs, vs_off) = if via_host {
                    (
                        &self.hosts[i],
                        c.hk() + u64::from(a) * cb,
                        &self.hosts[i],
                        c.hv() + u64::from(a) * cb,
                    )
                } else {
                    (
                        &self.caches[i],
                        c.k() + u64::from(a) * cb,
                        &self.caches[i],
                        c.v() + u64::from(a) * cb,
                    )
                };
                copies.push((ks, ks_off, dst, 0, klen));
                copies.push((vs, vs_off, dst, klen, klen));
                copies.push((
                    &self.caches[i],
                    c.pooled() + u64::from(a / 4) * 256,
                    dst,
                    2 * klen,
                    plen,
                ));
            }
        }
        let r = self.gpu.once(|r| {
            for &(src, so, dst, doff, n) in &copies {
                r.copy(src, so, dst, doff, n);
            }
        });
        if r.is_ok() {
            self.page_stats.hits += verified;
            self.page_stats.copies += jobs.len() as u64;
        }
        r
    }

    /// Materializes a paged park's first `len` cells: into the ring (short
    /// parks) or the host planes at full stride (long ones), prefix-clipped
    /// to `len`. Pages whose store entry is already seated on the device
    /// (same entry id as the resident sequence, range covered by tier
    /// state) are skipped — their bytes are already correct in place.
    /// Tier bookkeeping mirrors the packed-copy paths.
    pub(super) fn restore_pages(&mut self, p: &Parked, len: u32) -> Result<()> {
        assert!(
            p.pages
                .iter()
                .all(|&id| self.page_store[id].bufs.len() == self.caches.len()),
            "parked by another decoder"
        );
        self.store_tick += 1;
        // Count only — `page_ranges` would allocate a Vec these bounds discard.
        let page_count = len.div_ceil(PAGE_CELLS) as usize;
        for &id in &p.pages[..page_count.min(p.pages.len())] {
            self.page_store[id].last_used = self.store_tick;
        }
        let c = self.cache_layout();
        let cb = AttnCache::cell_bytes(self.kv_q8);
        let to_host = len > self.kv_hot;
        let covered = self.resident_covered(to_host);
        let skip = skip_mask(&self.seated_pages, &p.pages, covered, len);
        let npages = page_count.min(p.pages.len());
        let shared_now = p.pages[..npages]
            .iter()
            .filter(|&&id| self.page_store[id].refs > 1)
            .count() as u64;
        let mut skipped: u64 = 0;
        let result = self.gpu.once(|r| {
            for (pi, &id) in p.pages.iter().enumerate() {
                let a = pi as u32 * PAGE_CELLS;
                if a >= len {
                    break;
                }
                let page_end = (a + PAGE_CELLS).min(p.len);
                if skip.get(pi).copied().unwrap_or(false) {
                    skipped += 1;
                    continue;
                }
                let b = page_end.min(len);
                let full_k = u64::from(page_end - a) * cb;
                let klen = u64::from(b - a) * cb;
                let plen = u64::from(b.div_ceil(4) - a / 4) * 256;
                for (i, buf) in self.page_store[id].bufs.iter().enumerate() {
                    if to_host {
                        r.copy(buf, 0, &self.hosts[i], c.hk() + u64::from(a) * cb, klen);
                        r.copy(
                            buf,
                            full_k,
                            &self.hosts[i],
                            c.hv() + u64::from(a) * cb,
                            klen,
                        );
                    } else {
                        r.copy(buf, 0, &self.caches[i], c.k() + u64::from(a) * cb, klen);
                        r.copy(
                            buf,
                            full_k,
                            &self.caches[i],
                            c.v() + u64::from(a) * cb,
                            klen,
                        );
                    }
                    r.copy(
                        buf,
                        2 * full_k,
                        &self.caches[i],
                        c.pooled() + u64::from(a / 4) * 256,
                        plen,
                    );
                }
            }
        });
        if result.is_ok() {
            self.page_stats.skips += skipped;
            if skipped > 0 {
                self.page_stats.branch_skips += 1;
                eprintln!("restore: skipped {skipped} resident pages (shared prefix)");
            }
            self.page_stats.shared_traversals += shared_now;
            self.seated_pages = p.pages[..page_count].to_vec();
        } else {
            self.seated_pages.clear();
        }
        if to_host {
            if result.is_ok() {
                self.tier_replaced(len);
            } else {
                self.tier_replaced(0);
            }
        } else if c.tiered() {
            if result.is_ok() {
                self.tier_restored_ring(len);
            } else {
                self.tier_replaced(0);
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_ranges_cover_len() {
        assert_eq!(page_ranges(0), Vec::<(u32, u32)>::new());
        assert_eq!(page_ranges(1), [(0, 1)]);
        assert_eq!(page_ranges(1024), [(0, 1024)]);
        assert_eq!(page_ranges(1025), [(0, 1024), (1024, 1025)]);
        let rs = page_ranges(94_143);
        assert_eq!(rs.len(), 92);
        assert_eq!(rs[0], (0, 1024));
        assert_eq!(rs[91], (93_184, 94_143));
        // page starts stay block-aligned (pooled slicing relies on it)
        assert!(rs.iter().all(|&(a, _)| a % 4 == 0));
    }

    #[test]
    fn token_hash_is_position_sensitive() {
        let a = [1u32, 2, 3, 4];
        let b = [1u32, 2, 3, 5];
        assert_eq!(token_hash(&a), token_hash(&a));
        assert_ne!(token_hash(&a), token_hash(&b));
        assert_ne!(token_hash(&a[..2]), token_hash(&a[2..]));
    }

    #[test]
    fn plan_with_index_hits_shared_prefix_only() {
        use std::collections::HashMap;
        let len = 4096;
        let seq_a: Vec<u32> = (0..len).map(|t| if t < 2048 { 7 } else { 8 }).collect();
        let seq_b: Vec<u32> = (0..len).map(|t| if t < 2048 { 7 } else { 9 }).collect();
        // Index as after parking A: pages 0..4 under A's keys.
        let mut index: HashMap<(u32, u64), Vec<usize>> = HashMap::new();
        for (pi, &(a, b)) in page_ranges(len).iter().enumerate() {
            index
                .entry((a, token_hash(&seq_a[a as usize..b as usize])))
                .or_default()
                .push(pi);
        }
        let occupied = vec![true; 4];
        let plan_a = plan_with_index(&index, &occupied, len, &seq_a);
        assert!(plan_a.iter().all(|p| matches!(p, PagePlan::Hit(_))));
        let plan_b = plan_with_index(&index, &occupied, len, &seq_b);
        assert_eq!(
            plan_b,
            vec![
                PagePlan::Hit(0),
                PagePlan::Hit(1),
                PagePlan::Miss,
                PagePlan::Miss
            ]
        );
        // An index hit on a reclaimed (unoccupied) entry is a miss.
        let plan_b_dead = plan_with_index(&index, &[false, true, true, true], len, &seq_b);
        assert_eq!(plan_b_dead[0], PagePlan::Miss);
        assert_eq!(plan_b_dead[1], PagePlan::Hit(1));
    }

    #[test]
    fn reclaim_order_coldest_first_partial() {
        // (refs, last_used, bytes): live entries and tombstones never chosen.
        let meta = [
            (0, 30, 100),
            (1, 1, 100),
            (0, 10, 100),
            (0, 20, 300),
            (0, 5, 0),
        ];
        assert_eq!(reclaim_order(&meta, 150), vec![2, 3]);
        assert_eq!(reclaim_order(&meta, 100), vec![2]);
        assert_eq!(reclaim_order(&meta, 0), Vec::<usize>::new());
        assert_eq!(reclaim_order(&meta, u64::MAX), vec![2, 3, 0]);
    }

    #[test]
    fn skip_mask_requires_seated_match_and_coverage() {
        let seated = [10, 11, 12, 13];
        let same = [10, 11, 12, 13];
        let diff_tail = [10, 11, 99, 13];
        // Full coverage: all pages of the identical seating skip.
        assert_eq!(skip_mask(&seated, &same, 4096, 4096), vec![true; 4]);
        // Coverage boundary cuts mid-list.
        assert_eq!(
            skip_mask(&seated, &same, 2048, 4096),
            vec![true, true, false, false]
        );
        // A divergent page never skips, neighbours still do.
        assert_eq!(
            skip_mask(&seated, &diff_tail, 4096, 4096),
            vec![true, true, false, true]
        );
        // Shorter seating (prefix not yet materialized): no skip past it.
        assert_eq!(
            skip_mask(&seated[..2], &same, 4096, 4096),
            vec![true, true, false, false]
        );
        // Zero coverage: nothing skips.
        assert_eq!(skip_mask(&seated, &same, 0, 4096), vec![false; 4]);
    }

    #[test]
    fn skip_mask_unaligned_len_clamps_to_restore_extent() {
        // PAGE_CELLS = 1024; len = 6000 is not a multiple, so page_ranges(6000)
        // ends with a partial page [5120, 6000). skip_mask clamps that page's
        // coverage check to `len` (the restore extent), not the full page end
        // (6144); this is what lets a prefix restore (len < parked len) skip the
        // partial page exactly once its needed tokens are covered.
        let seated = [0, 1, 2, 3, 4, 5];
        let same = [0, 1, 2, 3, 4, 5];
        // Full coverage of the unaligned length: all six pages skip.
        assert_eq!(skip_mask(&seated, &same, 6000, 6000), vec![true; 6]);
        // One token short of len: the partial last page (b = 6000) does NOT skip.
        assert_eq!(
            skip_mask(&seated, &same, 5999, 6000),
            vec![true, true, true, true, true, false]
        );
        // Coverage ending at 4096: pages 0..3 skip; the partial page does not.
        assert_eq!(
            skip_mask(&seated, &same, 4096, 6000),
            vec![true, true, true, true, false, false]
        );
    }
}
