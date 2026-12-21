//! Memory report at load (TODO B9): what the decoder holds per buffer class and heap, the heap budgets,
//! the process's own tally per heap, checkpoint and park bytes.

use super::*;
use crate::weights::DeviceWeights;
use gpu::{HeapBudget, Held};

const HEAPS: [Heap; 3] = [Heap::Device, Heap::Bar, Heap::Host];

/// Snapshot from [`Decoder::memory_report`].
#[derive(Clone, Debug)]
pub struct MemoryReport {
    /// (class, heap, bytes) of every buffer the weights and the decoder own, in allocation order.
    pub rows: Vec<(&'static str, Heap, u64)>,
    /// The process's own tally per heap ([`Gpu::held`]): includes staging and anything else
    /// allocated through the same device.
    pub held: [(Heap, Held); 3],
    /// The driver's budget per heap (`None` if the heap has no memory type here).
    pub budget: [(Heap, Option<HeapBudget>); 3],
    /// Bytes [`Decoder::park`] copies per sequence position (host), besides the checkpoints it takes.
    pub park_per_token: u64,
    /// Checkpoints held (count; their bytes are the "checkpoints" rows).
    pub checkpoints: usize,
    /// Regions of the prefill scratch, if it is allocated.
    pub prefill: Option<PrefillPlan>,
}

fn mib(b: u64) -> f64 {
    b as f64 / (1u64 << 20) as f64
}

impl MemoryReport {
    /// Bytes of the rows in `heap`.
    pub fn sum(&self, heap: Heap) -> u64 {
        self.rows.iter().filter(|r| r.1 == heap).map(|r| r.2).sum()
    }

    /// Human-readable lines (MiB).
    pub fn lines(&self) -> Vec<String> {
        let mut v = vec!["memory (MiB)            device       BAR      host".to_string()];
        let mut classes: Vec<&str> = Vec::new();
        for r in &self.rows {
            if !classes.contains(&r.0) {
                classes.push(r.0);
            }
        }
        let cell = |c: &str, h: Heap| -> String {
            let b: u64 = self
                .rows
                .iter()
                .filter(|r| r.0 == c && r.1 == h)
                .map(|r| r.2)
                .sum();
            if b == 0 {
                format!("{:>9}", "")
            } else {
                format!("{:9.1}", mib(b))
            }
        };
        for c in classes {
            v.push(format!(
                "  {c:<20} {} {} {}",
                cell(c, Heap::Device),
                cell(c, Heap::Bar),
                cell(c, Heap::Host)
            ));
        }
        let col = |f: &dyn Fn(Heap) -> String| HEAPS.map(f).join(" ");
        v.push(format!(
            "  {:<20} {}",
            "= listed",
            col(&|h| format!("{:9.1}", mib(self.sum(h))))
        ));
        v.push(format!(
            "  {:<20} {}",
            "process holds",
            col(&|h| format!("{:9.1}", mib(self.held[h as usize].1.bytes)))
        ));
        v.push(format!(
            "  {:<20} {}",
            "  high-water",
            col(&|h| format!("{:9.1}", mib(self.held[h as usize].1.peak)))
        ));
        let bud = |f: fn(&HeapBudget) -> u64| {
            col(&|h| match &self.budget[h as usize].1 {
                Some(b) => format!("{:9.1}", mib(f(b))),
                None => format!("{:>9}", "-"),
            })
        };
        v.push(format!("  {:<20} {}", "heap size", bud(|b| b.size)));
        v.push(format!("  {:<20} {}", "budget", bud(|b| b.budget)));
        v.push(format!("  {:<20} {}", "usage (driver)", bud(|b| b.usage)));
        v.push(format!("  {:<20} {}", "free", bud(|b| b.free())));
        v.push(format!(
            "  checkpoints held {}; park copies {:.1} KB per position + its checkpoints",
            self.checkpoints,
            self.park_per_token as f64 / 1e3
        ));
        if let Some(p) = &self.prefill {
            v.extend(p.lines());
        }
        v
    }
}

impl PrefillPlan {
    /// Human-readable lines (MiB).
    pub fn lines(&self) -> Vec<String> {
        let mut v = vec![format!(
            "  prefill scratch, chunks of {} tokens: {:.1} MiB",
            self.tokens,
            mib(self.bytes())
        )];
        for (n, b) in &self.regions {
            v.push(format!("    {n:<38} {:8.1}", mib(*b)));
        }
        let fam: Vec<String> = self
            .families
            .iter()
            .map(|(n, b)| format!("{n} {:.1}", mib(*b)))
            .collect();
        v.push(format!(
            "    family region = largest of: {}",
            fam.join(", ")
        ));
        v
    }
}

impl<'g> Decoder<'g> {
    /// What the weights `w` and this decoder hold, per buffer class and heap (TODO B9).
    pub fn memory_report(&self, w: &DeviceWeights) -> MemoryReport {
        let mut rows: Vec<(&'static str, Heap, u64)> = Vec::new();
        let mut add = |c: &'static str, b: &Buffer| rows.push((c, b.heap, b.size));
        for a in &w.arenas {
            add("weights", &a.buffer);
        }
        add("step buffer", &self.step);
        add("decode scratch", &self.scratch.buffer);
        add("GDN states", &self.states.buffer);
        let n = self.caches.len();
        for b in &self.caches[..n - 1] {
            add("K/V caches", b);
        }
        add("MTP K/V cache", &self.caches[n - 1]);
        for b in &self.hosts {
            add("K/V history (host)", b);
        }
        for b in &self.host_spare {
            add("K/V history (host, spare)", b);
        }
        for e in &self.page_store {
            if e.refs == 0 {
                for b in &e.bufs {
                    add("paged K/V (host, pool)", b);
                }
            }
        }
        for b in &self.slotbufs {
            add("K/V slots", b);
        }
        add("window scratch", &self.wscratch.buffer);
        if let Some(w) = &self.wide {
            add("wide verification", &w.buf);
            add("wide verification", &w.step);
        }
        if let Some(sl) = &self.short {
            add("draft shortlist", &sl.head);
            add("draft shortlist", &sl.map);
        }
        if let Some(sn) = &self.snap {
            add("debug snapshots", sn);
        }
        for s in &self.slots {
            add("checkpoints", &s.buf);
        }
        for b in &self.slot_free {
            add("checkpoints (free)", b);
        }
        for (c, b) in self.seats_rows() {
            add(c, b);
        }
        let e = self.elog_bytes();
        if e > 0 {
            rows.push(("expert log", Heap::Host, e));
        }
        if let Some(mc) = &self.moe_cache {
            let (dev, bar, host) = mc.memory_bytes();
            rows.push(("MoE cache pool", Heap::Device, dev));
            rows.push(("MoE cache ptrs", Heap::Bar, bar));
            rows.push(("MoE cache ids", Heap::Host, host));
        }
        if let Some(p) = &self.pf {
            let (scratch, bar) = p.bytes();
            rows.push(("prefill scratch", Heap::Device, scratch));
            rows.push(("prefill step + PLE", Heap::Bar, bar));
        }
        MemoryReport {
            rows,
            held: HEAPS.map(|h| (h, self.gpu.held(h))),
            budget: HEAPS.map(|h| (h, self.gpu.budget(h).ok())),
            park_per_token: self.park_bytes_per_token(),
            checkpoints: self.slots.len(),
            prefill: self.pf.as_ref().map(|_| {
                Self::prefill_batch_plan_on(
                    Some(&self.gpu.name),
                    self.ctx,
                    self.kv_hot,
                    pf_max(),
                    pf_batch(),
                )
            }),
        }
    }
}
