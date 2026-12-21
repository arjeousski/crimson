//! Pre-upload admission. One snapshot per physical heap. No Vulkan operations in choose().
use crate::{attn, decode, weights};
use gguf::Model;
use gpu::{Gpu, Heap, HeapBudget, device_keep};
use weights::{Plan, SpillOrder};

/// Allow for driver allocations and page rounding beyond the logical buffers.
pub const DRIVER_SLACK: u64 = 8 << 20;

/// Diagnostic caps deliberately emulate a smaller board. A production XTX
/// stays resident even when a competing allocation makes it too small.
pub fn auto_count(name: &str, cap: Option<u64>, previous: Option<usize>) -> Option<usize> {
    let model = name.split_once(" (").map_or(name, |(model, _)| model);
    if cap.is_none() && model.ends_with("RX 7900 XTX") {
        Some(0)
    } else {
        previous
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Snapshot {
    /// Device, BAR and system heap indices in that order.
    pub indices: [u32; 3],
    pub raw: [HeapBudget; 3],
    pub ram: u64,
    pub cap: Option<u64>,
}

impl Snapshot {
    pub fn read(g: &Gpu, cap: Option<u64>) -> Result<Self, String> {
        let ids = [Heap::Device, Heap::Bar, Heap::Host];
        let mut indices = [0; 3];
        let mut raw = [HeapBudget {
            size: 0,
            budget: 0,
            usage: 0,
        }; 3];
        for (i, h) in ids.into_iter().enumerate() {
            indices[i] = g.heap_index(h).map_err(|e| e.to_string())?;
            raw[i] = match indices[..i].iter().position(|&x| x == indices[i]) {
                Some(first) => raw[first],
                None => g.raw_budget(h).map_err(|e| e.to_string())?,
            };
        }
        let ram = gpu::placement_ram().ok_or("available system RAM unknown")?;
        if g.integrated {
            return Err("budgeted placement requires a discrete GPU".into());
        }
        Ok(Self {
            indices,
            raw,
            ram,
            cap,
        })
    }

    pub fn effective(&self, i: usize) -> HeapBudget {
        self.raw[i].capped(if i == 2 { None } else { self.cap })
    }

    fn validate(&self) -> Result<(), String> {
        let [device, bar, host] = self.indices;
        if device == host || bar == host {
            return Err("budgeted placement requires a separate host heap".into());
        }
        if device == bar {
            let [a, b, _] = self.raw;
            if (a.size, a.budget, a.usage) != (b.size, b.budget, b.usage) {
                return Err("inconsistent snapshots for shared BAR".into());
            }
        }
        for (i, h) in self.raw.iter().enumerate() {
            if h.size == 0 || h.budget > h.size {
                return Err(format!("invalid budget for heap {}", self.indices[i]));
            }
        }
        Ok(())
    }
}

/// Actual decoder layouts. The device total from text_buffers already includes KV and MTP.
#[derive(Clone, Copy, Debug)]
pub struct Runtime {
    pub ctx: u32,
    pub hot: u32,
    pub q8: bool,
    pub seqs: usize,
    /// Zero for text windows without bulk prefill.
    pub chunk: u32,
    pub shortlist: u64,
    pub row: u64,
    pub ple: u64,
    pub reserve: u64,
    pub cache_limit: Option<u64>,
    pub park: u64,
    /// Parameters, streamed tiles and I/O. Scratch is lent by prefill.
    pub vision: Option<(u64, u64, u64)>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Cost {
    pub keep: gpu::DeviceKeep,
    pub decoder: u64,
    pub slots: u32,
    /// Includes both ring planes, pooled keys and the eight raw indexer keys.
    pub kv: u64,
    pub ring_planes: u64,
    pub pooled_keys: u64,
    pub slot_bytes: u64,
    pub host_kv: u64,
    pub prefill: u64,
    pub gather_ram: u64,
    pub bar: u64,
    pub checkpoints: u64,
    pub park_target: u64,
    pub vision_device: u64,
    pub vision_host: u64,
    pub vision_ram: u64,
    pub host_keep: u64,
    pub reserve: u64,
    pub ple: u64,
}

fn aligned(n: u64) -> u64 {
    n.next_multiple_of(gpu::ALIGN)
}

impl Runtime {
    pub fn cost(&self) -> Result<Cost, String> {
        self.cost_with_batch(self.chunk)
    }

    /// The batch replaces the old scratch layout. Charge it and its BAR
    /// staging once, with a single device reserve in Cost::price.
    pub fn cost_with_batch(&self, batch: u32) -> Result<Cost, String> {
        self.cost_on(None, batch)
    }

    /// Match the device-specific scratch that the admitted worker will allocate.
    pub fn cost_on(&self, name: Option<&str>, batch: u32) -> Result<Cost, String> {
        let Self {
            ctx,
            hot,
            q8,
            seqs,
            chunk,
            ..
        } = *self;
        // The sliced indexer needs whole 32768-block slices. The four larger
        // layouts are planning targets, not a list of enabled server modes.
        if !attn::valid_layout(ctx, hot, q8, seqs)
            || ctx < attn::HOT_MIN
            || !hot.is_multiple_of(1024)
            || chunk > decode::PF_MAX
            || !chunk.is_multiple_of(64)
            || chunk > hot
            || !decode::Decoder::batch_fits_ring(chunk, batch, hot)
            || (self.vision.is_some() && chunk == 0)
            || self.shortlist > 248320
            || self.row > 8192
        {
            return Err("invalid context, KV ring, seats, prefill or shortlist geometry".into());
        }
        #[cfg(feature = "kv-sweep")]
        decode::Decoder::check_sweep_layout(self).map_err(|e| e.to_string())?;
        let host_kv = decode::resident_host_bytes(ctx, hot, q8, seqs);
        let mut decoder = decode::text_buffers(ctx, hot, q8, seqs).map_err(|e| e.to_string())?
            - host_kv
            - decode::STEP_BYTES
            + aligned(self.shortlist * self.row);
        let slots = attn::seq_slots(ctx, hot, seqs);
        let count = 11 * seqs as u64;
        let block = attn::AttnCache::bytes_hot(ctx, q8, hot);
        let slot = attn::AttnCache::slot_bytes(ctx, q8, slots);
        if block.max(slot).max(host_kv / count) > gpu::ARENA_MAX {
            return Err("KV buffer exceeds allocation limit".into());
        }
        let kv = count * block;
        let slot_bytes = count * slot;
        let mut bar = decode::STEP_BYTES + aligned(4 * self.shortlist);
        let mut prefill = 0;
        if chunk > 0 {
            prefill = decode::Decoder::prefill_batch_plan_on(name, ctx, hot, chunk, batch).bytes();
            if prefill > gpu::ARENA_MAX {
                return Err("prefill scratch exceeds allocation limit".into());
            }
            bar += aligned(decode::Decoder::prefill_bar_bytes(batch));
        }
        let mut vision_host = 0;
        let mut vision_device = 0;
        let mut vision_ram = 0;
        if let Some((params, tiles, io)) = self.vision {
            if [params, tiles, io].iter().any(|&v| v > gpu::ARENA_MAX) {
                return Err("projector buffer exceeds allocation limit".into());
            }
            vision_device = aligned(params);
            bar += u64::from(ctx) * 16 * seqs as u64 + aligned(4 * u64::from(chunk));
            vision_host = aligned(tiles) + aligned(io) + u64::from(chunk) * 2048 * 4;
            vision_ram = 512 << 20; // embedding cache
        }
        let available = self
            .cache_limit
            .unwrap_or(u64::MAX)
            .checked_sub(host_kv)
            .ok_or("host cache limit below resident KV")?;
        let checkpoints = decode::checkpoint_capacity(seqs).min(available);
        // The shelf shares the optional host cache limit with checkpoints.
        // Extra handed-over histories and spares must pass cache_room() at runtime.
        let park_target = self.park.min(available - checkpoints);
        if park_target > 1024 << 30 {
            return Err("park budget exceeds 1024 GiB".into());
        }
        decoder = aligned(decoder);
        Ok(Cost {
            keep: gpu::DeviceKeep::default(),
            decoder,
            slots,
            kv,
            ring_planes: count * attn::AttnCache::host_bytes(hot, q8),
            pooled_keys: count * u64::from(ctx / 4) * 256,
            slot_bytes,
            host_kv,
            prefill,
            gather_ram: decode::Decoder::prefill_gather_bytes(batch, seqs),
            bar,
            checkpoints,
            park_target,
            vision_device,
            vision_host,
            vision_ram,
            host_keep: decode::HOST_KEEP,
            reserve: self.reserve,
            ple: self.ple,
        })
    }
}

#[derive(Debug)]
pub struct Admission {
    pub plan: Plan,
    pub layers: Vec<usize>,
    /// Peak including headroom, grouped by physical heap. Shared BAR has zero separate charge.
    pub need: [u64; 3],
    pub system: u64,
    pub cost: Cost,
}

impl Admission {
    /// Recheck the exact selected weights, allowing only optional cache reductions.
    pub fn recheck(self, s: &Snapshot) -> Result<Self, String> {
        let a = self.cost.price(self.plan, self.layers, s)?;
        a.check(s)?;
        Ok(a)
    }

    pub fn check(&self, snapshot: &Snapshot) -> Result<(), String> {
        snapshot.validate()?;
        for (i, name) in ["device", "BAR", "host", "system RAM"].iter().enumerate() {
            let (need, free) = if i == 3 {
                (self.system, snapshot.ram)
            } else {
                (self.need[i], snapshot.effective(i).free())
            };
            if need > free {
                return Err(format!(
                    "{name}: need {need} bytes, free {free}, short {} bytes",
                    need - free
                ));
            }
        }
        Ok(())
    }

    pub fn upload(
        self,
        gpu: &Gpu,
        model: &Model,
    ) -> gpu::Result<(weights::DeviceWeights, weights::LoadReport)> {
        self.upload_cancellable(gpu, model, &|| false)
    }

    pub fn upload_cancellable(
        self,
        gpu: &Gpu,
        model: &Model,
        cancelled: &dyn Fn() -> bool,
    ) -> gpu::Result<(weights::DeviceWeights, weights::LoadReport)> {
        #[cfg(feature = "kv-sweep")]
        {
            crate::decode::Decoder::check_sweep_options()?;
            // price() includes DEVICE_KEEP and charges a shared BAR only once.
            gpu.sweep_budget(self.need[0] - self.cost.keep.bytes() + self.need[1], true)?;
        }
        weights::upload_plan(gpu, model, self.plan, cancelled)
    }
}

impl Cost {
    /// Device bytes beyond the weights. Fork merged-heap gate (restored
    /// 2026-12-12 after the combined check caused a decode regression): on a
    /// shared BAR/device heap the model's BAR-resident tensors draw on the same
    /// physical bytes the device plan is fitted against, but the MoE pool sizes
    /// from live free at load (MoeCache::new) and absorbs them; charging them here
    /// as well double-counts and tips one extra layer to host vs the tuned serving
    /// geometry ({15,19,20,24} at hot 65536). DRIVER_SLACK is dropped for the same
    /// reason: DEVICE_KEEP carries the driver margin. The gate is heap-layout
    /// independent, so `shared` is accepted for API compatibility but unused; the
    /// overflow guard lives in price()'s checked_add.
    pub fn device_reserve(&self, _shared: bool) -> Result<u64, String> {
        let local = self.decoder + self.prefill + self.vision_device + self.keep.bytes();
        Ok(local.max(self.reserve))
    }

    fn price(&self, p: Plan, layers: Vec<usize>, s: &Snapshot) -> Result<Admission, String> {
        let shared = s.indices[0] == s.indices[1];
        let bar = p.bytes(Heap::Bar) + self.bar;
        let reserve = self.device_reserve(shared)?;
        let device = p
            .bytes(Heap::Device)
            .checked_add(reserve)
            .ok_or("device size overflow")?;
        let staging = 2 * weights::STAGING;
        let host_weights = p.bytes(Heap::Host);
        let upload = staging
            .checked_add(self.reserve)
            .ok_or("staging size overflow")?;
        let live = self.host_kv + self.vision_host;
        let tower = if self.vision_host > 0 { staging } else { 0 };
        // The decoder checks HOST_KEEP even for untiered optional buffers.
        // Price whole checkpoint slots first, then use spare room for parking.
        let heap_room = s
            .effective(2)
            .free()
            .saturating_sub(host_weights + live + self.host_keep);
        let ram_room = s
            .ram
            .saturating_sub(self.ple)
            .saturating_sub(self.gather_ram)
            .saturating_sub(host_weights + live + self.vision_ram + self.host_keep);
        let room = heap_room.min(ram_room);
        let slot = decode::checkpoint_capacity(1) / decode::CKPT_SLOTS as u64;
        let mut cost = *self;
        cost.checkpoints = room.min(self.checkpoints) / slot * slot;
        cost.park_target = self.park_target.min(room - cost.checkpoints);
        if cost.park_target < slot {
            cost.park_target = 0;
        }
        let cache = cost.checkpoints + cost.park_target;
        let keep = if self.host_kv > 0 || cache > 0 {
            self.host_keep
        } else {
            0
        };
        let tower_keep = if self.host_kv > 0 { self.host_keep } else { 0 };
        let serving = live + (tower + tower_keep).max(cache + keep);
        let host = host_weights
            .checked_add(upload.max(serving))
            .ok_or("host size overflow")?;
        let system = host_weights
            .checked_add(staging.max(live + tower.max(cache + self.vision_ram + self.gather_ram)))
            .and_then(|v| v.checked_add(self.ple))
            .and_then(|v| v.checked_add(self.host_keep))
            .ok_or("system RAM size overflow")?;
        Ok(Admission {
            plan: p,
            layers,
            need: [device, if shared { 0 } else { bar }, host],
            system,
            cost,
        })
    }
}

// ---------------------------------------------------------------------------
// Fork Budgets system (XT58) -- static load-time VRAM partition + derived budgets.
// ---------------------------------------------------------------------------

// One place computes every load-time partition the loader and MoE pool consume,
// instead of each re-deriving its slice from the live heap (the drift that
// produced the bar_shared and hot-ring merge bugs). Sized once from
// `(ctx, hot, q8, seqs)`:
// - `kv_bytes`: hot ring + pooled keys + slot headers, x11 caches (10 trunk + 1 MTP), per resident seat
// - `pf_bytes`: prefill scratch plan (passed in: it lives in `decode`)
// - `moe_target`: MoE pool target (`MOE_TARGET_MIB`, floored at slot planes + 840 MiB)
// - `fixed_bytes`: fixed decoder buffers (167 MiB, see `FIXED_BYTES`)
// - `keep`: resolved device keep (`gpu::device_keep()`, default `DEVICE_KEEP`)
//
// Active role: admission (`choose_serving`/`price`, above) is the serving path
// under `--auto-host-experts`. `Budgets` feeds it two ways -- `total()` becomes
// the loader reserve floor (`placement.rs`: `reserve = max(user, total())`) and
// `pool_avail` sizes `MoeCache`. `weight_budget`/`load_experts` are the legacy
// fit-gate, now reachable only from examples/tests (serving never calls
// `weights::load`). XT55 `--vram-cap-mib` applies underneath in `gpu::budget()`.
//
// Relation to `Runtime::cost()`/`Cost`: both derive KV/slots/prefill from the
// same attn primitives (`seq_slots`, `bytes_hot`) but compose them differently
// on purpose -- `Cost.kv` is the ring only, `kv_bytes` adds slot headers. Kept
// separate because folding one composition into the other would move admission's
// spill decision (a behaviour change), not merely tidy the arithmetic.

/// Fixed decoder buffers reserved at load, summed from the allocation sites
/// at serving geometry (ctx 262144, vision on, default shortlist): decode
/// scratch arena ~2.7 MiB + verify-window scratch ~10.8 + GDN states
/// 30 x 2,195,456 B = 62.8 + GDN/PLE commit stores ~7.7 + draft shortlist
/// ~78.8 + step/mrope BAR ~4.1 = ~167 MiB. (The pre-XT58 estimate was
/// 175 MiB. This term feeds only the loader reserve via `total()`; pool
/// sizing reads live free heap via `pool_avail` and does not consume it.)
/// Checkpoint slots are host buffers and are not counted here.
pub const FIXED_BYTES: u64 = 167 << 20;

/// The `MOE_TARGET_MIB` env knob (MiB, default 900), read like the other knobs.
pub fn moe_target_mib() -> u64 {
    std::env::var("MOE_TARGET_MIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(900)
}

#[derive(Clone, Copy, Debug)]
pub struct Budgets {
    /// KV slot blocks per cache, per seat (0 = untiered); reported by the load log line.
    pub slots: u32,
    pub kv_bytes: u64,
    pub pf_bytes: u64,
    /// Per-seat slot plane bytes (×11 caches); the moe_target floor covers all seats.
    pub slot_planes_bytes: u64,
    pub moe_target: u64,
    pub fixed_bytes: u64,
    pub keep: u64,
}

impl Budgets {
    /// The load-time partition for one configuration. `seqs` is the resident-sequence
    /// count (`--seqs`): each seat allocates its own ring at the per-seat `(ctx, hot)`
    /// the caller passes (auto mode divides them via `seq_room`; an explicit `--kv-hot`
    /// is used verbatim per seat), so the KV partition scales by `seqs`. An extra
    /// seat's own GDN state/store arenas (~70-80 MiB, `seat_new`) are not counted and
    /// remain within the `keep` margin. `moe_target_mib` is the `MOE_TARGET_MIB` value
    /// in MiB (see [`moe_target_mib`]).
    pub fn compute(
        ctx: u32,
        hot: u32,
        q8: bool,
        pf_bytes: u64,
        seqs: usize,
        moe_target_mib: u64,
    ) -> Self {
        let slots = if hot < ctx {
            crate::attn::seq_slots(ctx, hot, seqs)
        } else {
            0
        };
        let slot_head_bytes = if slots != 0 {
            crate::attn::AttnCache::slot_head_bytes(ctx, slots) * 11
        } else {
            0
        };
        let slot_planes_bytes = if slots != 0 {
            crate::attn::AttnCache::slot_planes_bytes(q8, slots).next_multiple_of(256) * 11
        } else {
            0
        };
        let kv_bytes = seqs.max(1) as u64
            * (crate::attn::AttnCache::bytes_hot(ctx, q8, hot) * 11 + slot_head_bytes);
        // XT29 C/E experiment: MOE_TARGET_MIB raises the MoeCache target. With KV_HOT
        // shrunk, raising it by the freed bytes keeps the reserve (and the spill set)
        // constant while the pool grows; alone it spills one more layer (zero-sum
        // reshuffle). Inert by default. The slot-planes floor scales with seats.
        let moe_target =
            (moe_target_mib << 20).max(slot_planes_bytes * seqs.max(1) as u64 + (840 << 20));
        Self {
            slots,
            kv_bytes,
            pf_bytes,
            slot_planes_bytes,
            moe_target,
            fixed_bytes: FIXED_BYTES,
            keep: device_keep(),
        }
    }

    /// Everything except the weights themselves and the pool's own growth beyond
    /// the target: what the loader must keep free above the weights placement.
    pub fn total(&self) -> u64 {
        self.kv_bytes + self.pf_bytes + self.fixed_bytes + self.moe_target + self.keep
    }
}

/// Device bytes available for the weights plan: live free minus the full reserve
/// and the BAR bytes that share the device heap.
pub fn weight_budget(gpu: &Gpu, reserve_total: u64, bar_shared_bytes: u64) -> gpu::Result<u64> {
    Ok(gpu
        .budget(Heap::Device)?
        .free()
        .saturating_sub(reserve_total + bar_shared_bytes))
}

/// Bytes available to the MoE pool after the prefill-scratch head reserve and
/// `DEVICE_KEEP` — `MoeCache::new`'s sizing input, computed once here.
pub fn pool_avail(gpu: &Gpu, head_reserve: u64) -> gpu::Result<u64> {
    Ok(gpu
        .budget(Heap::Device)?
        .free()
        .saturating_sub(head_reserve + device_keep()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn total_is_the_partition_sum() {
        let b = Budgets::compute(262144, 65536, true, 419 << 20, 1, 900);
        assert_eq!(
            b.total(),
            b.kv_bytes + b.pf_bytes + b.fixed_bytes + b.moe_target + b.keep
        );
        assert_eq!(b.keep, device_keep());
        assert_eq!(b.fixed_bytes, FIXED_BYTES);
        assert_eq!(b.pf_bytes, 419 << 20);
    }

    #[test]
    fn moe_target_has_planes_floor() {
        let b = Budgets::compute(262144, 65536, true, 0, 1, 1);
        assert!(b.moe_target >= b.slot_planes_bytes + (840 << 20));
        assert!(b.moe_target >= 900 << 20 || b.slot_planes_bytes + (840 << 20) < 900 << 20);
    }

    #[test]
    fn untiered_ctx_has_no_slot_planes() {
        let b = Budgets::compute(65536, 65536, true, 0, 1, 900);
        assert_eq!(b.slot_planes_bytes, 0);
        assert_eq!(b.moe_target, 900 << 20);
    }

    #[test]
    fn tiered_ring_grows_with_hot() {
        let small = Budgets::compute(262144, 65536, true, 0, 1, 900);
        let big = Budgets::compute(262144, 131072, true, 0, 1, 900);
        assert!(small.slots > 0);
        assert!(big.kv_bytes > small.kv_bytes);
        assert!(big.total() > small.total());
    }

    #[test]
    fn q8_ring_is_smaller_than_f16() {
        let q8 = Budgets::compute(262144, 65536, true, 0, 1, 900);
        let f16 = Budgets::compute(262144, 65536, false, 0, 1, 900);
        assert!(q8.kv_bytes < f16.kv_bytes);
    }

    #[test]
    fn seqs_one_is_the_single_seat_partition() {
        // seqs=1 must stay byte-identical to the pre-seqs accounting.
        let b = Budgets::compute(262144, 65536, true, 0, 1, 900);
        assert_eq!(b.slots, crate::attn::kv_slots(262144, 65536));
        assert_eq!(
            b.kv_bytes,
            crate::attn::AttnCache::bytes_hot(262144, true, 65536) * 11
                + crate::attn::AttnCache::slot_head_bytes(262144, b.slots) * 11
        );
    }

    #[test]
    fn seqs_two_charges_each_seat() {
        // Auto mode hands each seat its own ring (seq_room) and a per-seat slot
        // share; the decoder allocates both per seat (set_hot in decode/build.rs).
        let one = Budgets::compute(262144, 41984, true, 0, 1, 900);
        let two = Budgets::compute(262144, 41984, true, 0, 2, 900);
        assert_eq!(two.slots, crate::attn::seq_slots(262144, 41984, 2));
        assert!(two.slots < one.slots);
        let seat = crate::attn::AttnCache::bytes_hot(262144, true, 41984) * 11
            + crate::attn::AttnCache::slot_head_bytes(262144, two.slots) * 11;
        assert_eq!(two.kv_bytes, 2 * seat);
        assert!(two.kv_bytes > one.kv_bytes);
        // The MOE_TARGET_MIB floor covers every seat's slot planes.
        assert!(two.moe_target >= two.slot_planes_bytes * 2 + (840 << 20));
    }

    #[test]
    fn untiered_seqs_two_divides_the_context() {
        // Each seat keeps the whole untiered context as its ring; both are charged.
        let b = Budgets::compute(131072, 131072, true, 0, 2, 900);
        assert_eq!(b.slots, 0);
        assert_eq!(
            b.kv_bytes,
            2 * crate::attn::AttnCache::bytes_hot(131072, true, 131072) * 11
        );
    }
}

mod select;
