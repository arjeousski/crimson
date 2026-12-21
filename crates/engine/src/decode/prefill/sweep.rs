//! One active Q8 history, cold text only. During prefill the ten indexers
//! occupy the end of the allocation. Decode views interleave ring and indexer.
//! MTP and slot buffers keep their normal addresses throughout.
use super::*;

pub(super) const PAGE: u32 = 2048;
const LAYERS: u32 = 10;
pub(super) const CELL: u64 = 544;
mod layout;

// The separate replay build lets a loopback client close its socket at a
// chosen point in a real request. No waiting, injection or forced cancellation.
#[cfg(feature = "kv-replay")]
fn cancel_marker(phase: &str, w: Window) {
    if std::env::var_os("PF_KV_CANCEL_PROBE").is_some() {
        let t = crate::decode::trace::mono();
        eprintln!(
            "kv cancel probe {phase} {} {} {} {t:.9}",
            w.start, w.end, w.pin
        );
    }
}

pub(super) use layout::Layout;

#[cfg(feature = "kv-sweep")]
impl Decoder<'_> {
    pub(crate) fn check_sweep_layout(rt: &crate::budget::Runtime) -> Result<()> {
        if let Some((_, pages, true)) = layout::configured()? {
            if !rt.q8 || rt.seqs != 1 || rt.vision.is_some() || cfg!(feature = "causal-prefill") {
                return Err(gpu::Error::Missing(
                    "bounded sweep requires single-slot Q8 text".into(),
                ));
            }
            Layout::for_mode(rt.ctx, rt.hot, pages, true)?;
        }
        Ok(())
    }

    pub(crate) fn check_sweep_options() -> Result<()> {
        layout::configured().map(|_| ())
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Window {
    pub(super) start: u32,
    pub(super) end: u32,
    pub(super) pin: u32,
}

impl Window {
    #[cfg(any(test, feature = "kv-sweep"))]
    pub(super) fn plan(
        start: u32,
        end: u32,
        previous: u32,
        pinned: bool,
        pages: u32,
    ) -> Option<Self> {
        if end > 1048576 {
            return None;
        }
        let d = end.div_ceil(PAGE);
        let pin = if pinned {
            d.min(pages.checked_sub(d)? / (LAYERS - 1)) * PAGE
        } else {
            0
        };
        (start < end && d <= pages && start.min(pin) <= previous).then_some(Self {
            start,
            end,
            pin,
        })
    }
    pub(super) fn physical(self, pos: u32, i: u32) -> u32 {
        if pos < self.pin {
            (pos / PAGE * LAYERS + i) * PAGE + pos % PAGE
        } else {
            pos + (LAYERS - 1) * self.pin
        }
    }
}

pub(in crate::decode) struct Pool {
    pub(in crate::decode) buf: Buffer,
    #[cfg(feature = "kv-sweep")]
    pub(super) pinned: bool,
    active: Option<Window>,
    pub(super) layout: Layout,
}

impl Pool {
    pub(in crate::decode) fn allocate(
        g: &Gpu,
        ctx: u32,
        hot: u32,
        q8: bool,
        seqs: usize,
        vision: bool,
    ) -> Result<Option<Self>> {
        #[cfg(feature = "kv-sweep")]
        let config = layout::configured()?;
        #[cfg(not(feature = "kv-sweep"))]
        let config: Option<(bool, u32, bool)> = None;
        let Some((_pinned, pages, bounded)) = config else {
            return Ok(None);
        };
        let strict = std::env::var_os("PF_KV_SWEEP_PAGES").is_some();
        let fallback = |e| {
            if strict {
                Err(e)
            } else {
                eprintln!("sweep unavailable: {e:?}");
                Ok(None)
            }
        };
        if (!bounded && ctx != 524288)
            || !q8
            || seqs != 1
            || vision
            || !g.name.contains("RX 7900 XTX")
            || cfg!(feature = "causal-prefill")
        {
            return fallback(gpu::Error::Missing("unsupported sweep profile".into()));
        }
        let layout = if bounded {
            Layout::for_mode(ctx, hot, pages, true)
        } else {
            Layout::new(ctx, hot, pages)
        };
        let plan = match layout {
            Ok(plan) => plan,
            Err(e) => return fallback(e),
        };
        let buf = match g.buffer(Heap::Device, plan.bytes) {
            Ok(b) => b,
            Err(e @ gpu::Error::OutOfBudget { .. }) => return fallback(e),
            Err(e) => return Err(e),
        };
        if let Err(e) = plan.validate(buf.addr, plan.plane, plan.rings, buf.size) {
            g.free(buf);
            return Err(e);
        }
        let heaps = [Heap::Device, Heap::Bar, Heap::Host].map(|h| g.heap_index(h).ok());
        eprintln!(
            "sweep layout requested_pages={pages} effective_pages={pages} pool_bytes={} owner={} k=0..{} v={}..{} indexer={} ring={hot} copy=serial heaps={heaps:?}",
            2 * plan.plane,
            buf.size,
            plan.plane,
            plan.plane,
            2 * plan.plane,
            plan.rings
        );
        Ok(Some(Self {
            buf,
            #[cfg(feature = "kv-sweep")]
            pinned: _pinned,
            active: None,
            layout: plan,
        }))
    }

    fn index_at(&self, i: usize) -> u64 {
        assert!(i < LAYERS as usize);
        self.layout.rings + self.layout.index * i as u64
    }
}

impl pair::Local {
    #[cfg(feature = "kv-sweep")]
    pub(super) fn new(g: &Gpu, k: u64, v: u64, pin: u32) -> Result<Self> {
        use crate::pending::Pending;
        let make = |name, spv, spec: &[u32]| {
            g.kernel(name, spv, 32, spec)
                .map(|p| Pending::new(p, |p| g.destroy_kernel(p)))
        };
        let prep = make("sweep_prep", kernels::SWEEP_ATTN_PREP, &[1, 0, 0])?;
        let read = make("sweep_read", kernels::SWEEP_PF_ATTN_INDEPENDENT, &[0, 0])?;
        let dense = make("sweep_pair", kernels::SWEEP_PF_ATTN_PAIR, &[0, 0])?;
        Ok(Self {
            k,
            v,
            pin,
            prep: prep.commit(),
            read: read.commit(),
            dense: dense.commit(),
        })
    }
}

impl Decoder<'_> {
    pub(crate) fn sweeping(&self) -> bool {
        self.sweep.as_ref().is_some_and(|p| p.active.is_some())
    }

    pub(in crate::decode) fn sweep_index(&self, i: usize) -> Option<(&Buffer, u64)> {
        let pool = self.sweep.as_ref()?;
        pool.active?;
        (i < LAYERS as usize).then(|| (&pool.buf, pool.index_at(i)))
    }

    /// Called only from the one-slot prompt driver, after the exact batch
    /// boundaries are known. Any warm continuation uses the ordinary ring.
    #[cfg(feature = "kv-sweep")]
    pub(crate) fn sweep_step(&mut self, start: u32, n: u32, total: u32) -> Result<()> {
        let Some(pool) = &self.sweep else {
            return Ok(());
        };
        if pool.layout.bounded && std::env::var_os("PF_KV_BOUNDED_TRACE").is_some() {
            eprintln!("bounded batch start={start} n={n} total={total}");
        }
        if (total <= self.kv_hot && !pool.layout.bounded)
            || total > self.ctx
            || pf_max() != PAGE
            || pf_batch() != 4 * PAGE
            || self.pf_sel.is_some()
        {
            return self.sweep_finish();
        }
        if start != 0 && !self.sweeping() {
            return Ok(());
        }
        self.prefill_alloc()?;
        let pool = self.sweep.as_mut().unwrap();
        // The entire submitted batch must fit. At the first oversized batch,
        // fence and compact the mirrored prefix before recording any new keys.
        // Subsequent batches use the tiered reader (including direct host
        // reads on stage misses). Never restart a sweep inside this prompt.
        if pool.layout.bounded
            && start
                .checked_add(n)
                .is_some_and(|end| end.div_ceil(PAGE) > pool.layout.pages)
        {
            let pages = pool.layout.pages;
            self.sweep_finish()?;
            eprintln!("sweep tiered start={start} total={total} pages={pages}");
            return Ok(());
        }
        let previous = pool.active.map_or(0, |w| w.pin);
        let Some(w) = Window::plan(
            start,
            start
                .checked_add(n)
                .ok_or_else(|| gpu::Error::Missing("sweep overflow".into()))?,
            previous,
            pool.pinned,
            pool.layout.pages,
        ) else {
            return self.sweep_finish();
        };
        if pool.active.map_or(0, |w| w.end) != start || w.end > total {
            return self.sweep_finish();
        }
        let pf = self.pf.as_mut().unwrap();
        let Some(pair) = pf.pair.as_mut() else {
            return Ok(());
        };
        if pair.stats.is_some() {
            return Ok(());
        }
        if let Some(local) = &mut pair.local {
            local.pin = w.pin;
        } else {
            let k = pool.buf.addr;
            pair.local = Some(pair::Local::new(self.gpu, k, k + pool.layout.plane, w.pin)?);
            eprintln!(
                "sweep begin pinned={} pages={} hot={} total={total}",
                pool.pinned, pool.layout.pages, self.kv_hot
            );
        }
        if survey::enabled() {
            eprintln!(
                "kv_window {} {} {} {} {} {} {}",
                w.start,
                w.end,
                w.pin,
                pool.layout.pages,
                pool.buf.addr,
                pool.buf.addr + pool.layout.plane,
                pool.buf.addr + pool.layout.rings
            );
        }
        pool.active = Some(w);
        #[cfg(feature = "kv-replay")]
        cancel_marker("batch", w);
        Ok(())
    }

    /// A barrier precedes reuse of the shared suffix. Copy each plane in
    /// one range except when fresh writes cross interleaved prefix pages.
    pub(super) fn sweep_copy(&self, r: &mut Recorder, ia: usize, pos: u32, load: bool) {
        let Some(pool) = &self.sweep else { return };
        let Some(w) = pool.active else { return };
        let (mut at, end) = if load && pos == w.start {
            (w.pin, w.start)
        } else if !load && pos == w.end {
            (w.start, w.end)
        } else {
            return;
        };
        if at >= end {
            return;
        }
        #[cfg(feature = "kv-replay")]
        if !load && ia == 0 {
            cancel_marker("record_mirror", w);
        }
        r.phase(if load { "history_h2d" } else { "append_d2h" });
        let (mut copied, mut regions) = (0, 0);
        r.barrier();
        while at < end {
            let next = if at < w.pin {
                end.min((at / PAGE + 1) * PAGE)
            } else {
                end
            };
            let off = u64::from(w.physical(at, ia as u32)) * CELL;
            let bytes = u64::from(next - at) * CELL;
            assert!(off + bytes <= pool.layout.plane);
            for plane in 0..2 {
                let src = (plane * u64::from(self.ctx) + u64::from(at)) * CELL;
                let dst = plane * pool.layout.plane + off;
                let host = &self.hosts[ia];
                copied += if load {
                    r.copy_bytes(host, src, &pool.buf, dst, bytes)
                } else {
                    r.copy_bytes(&pool.buf, dst, host, src, bytes)
                };
                regions += 1;
            }
            at = next;
        }
        r.barrier();
        if self.kv_trace() {
            let kind = if load { "history_h2d" } else { "append_d2h" };
            eprintln!("kv_region {} {ia} {kind} {copied} {regions}", w.start);
        }
    }

    /// All batches have fenced. Compact indexers toward lower addresses
    /// before the first ring write. The last indexer is already in place.
    pub(crate) fn sweep_finish(&mut self) -> Result<()> {
        let Some(pool) = &self.sweep else {
            return Ok(());
        };
        let Some(w) = pool.active else { return Ok(()) };
        let n = w.end;
        #[cfg(feature = "kv-replay")]
        cancel_marker("handoff", w);
        let start = std::time::Instant::now();
        survey::once(self.gpu, self.kv_trace(), "index", n, |r| {
            let mut bytes = 0;
            r.barrier();
            for (src, dst) in pool.layout.moves() {
                bytes += r.copy_bytes(&pool.buf, src, &pool.buf, dst, pool.layout.index);
                r.barrier();
            }
            bytes
        })?;
        self.tier_copy(tier::TRUNK, n.saturating_sub(self.kv_hot), n, false)?;
        if self.kv_slots != 0 {
            self.slots_clear(tier::TRUNK)?;
        }
        self.slot_top[tier::TRUNK] = 0;
        self.tier[tier::TRUNK] = tier::Tier::mirrored(n, self.kv_hot);
        self.clear_sweep();
        #[cfg(feature = "kv-replay")]
        cancel_marker("complete", w);
        eprintln!(
            "sweep handoff positions={n} ns={}",
            start.elapsed().as_nanos()
        );
        Ok(())
    }

    pub(in crate::decode) fn clear_sweep(&mut self) {
        if let Some(pool) = &mut self.sweep {
            pool.active = None;
            if let Some(l) = self
                .pf
                .as_mut()
                .and_then(|pf| pf.pair.as_mut())
                .and_then(|p| p.local.take())
            {
                for k in [l.prep, l.read, l.dense] {
                    self.gpu.destroy_kernel(k);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
