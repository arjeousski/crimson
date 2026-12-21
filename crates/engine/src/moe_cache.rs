//! GPU MoE LRU cache for spilled (host-resident) routed-expert layers.
//!
//! Each spilled layer keeps its 256 experts in `Heap::Host` and exposes 3 `u64[256]` pointer
//! tables in `Heap::Bar` (`w_stride == 0` mode in `mvr_iq4_xs` / `mvr_q4_k`). Hot experts are
//! cached in a contiguous `Heap::Device` pool and addressed via the pointer tables with zero
//! command-buffer re-recording.

use crate::decode::{Layer, N_LAYER};
use crate::moe::{MoeW, N_EXPERT};
use crate::weights::DeviceWeights;
use gpu::{Args, Buffer, Gpu, Heap, Kernel, Recorder, Result, ReusableCmd, kernels, vk};
use std::time::Instant;

const NONE: u16 = u16::MAX;
const N_EXP: usize = N_EXPERT as usize;

/// Resolves a slot's device address (v2 storage-backend abstraction): slots `[0, ext_n_pool)`
/// live in the dedicated pool, `[ext_n_pool, ...)` in the attached ext region starting at
/// `ext_base`. Pure so the boundary behaviour is testable without a GPU.
fn slot_addr(pool_addr: u64, ext_base: u64, ext_n_pool: usize, slot: u16, slot_bytes: u64) -> u64 {
    if (slot as usize) < ext_n_pool {
        pool_addr + slot as u64 * slot_bytes
    } else {
        ext_base + (slot as usize - ext_n_pool) as u64 * slot_bytes
    }
}

/// Extension slots an attach may add without pushing any slot id to or above [`NONE`] (slot ids
/// are u16 and `NONE` means "absent"); 0 when the space is exhausted.
fn ext_attach_extra(n_slots: usize, n_extra: usize) -> usize {
    n_extra.min((NONE as usize).saturating_sub(n_slots))
}

/// Pure ownership clear for [`MoeCache::invalidate_ext`]: clears every `slot_of` reference and
/// `owner` entry pointing into the ext band `[ext_n_pool, n_slots_max)`, zeroes their `last_used`
/// stamps, and rewinds `filled` to the pool boundary so ext slots re-allocate sequentially. Pool
/// band `[0, ext_n_pool)` keeps its ownership. Returns the cleared `(layer, expert)` pairs so the
/// caller can repoint directories and refresh device mirrors — the side effects stay out of this
/// pure path.
fn clear_ext_ownership(
    owner: &mut [(u16, u16)],
    last_used: &mut [u64],
    slot_of: &mut [[u16; N_EXP]],
    filled: &mut usize,
    ext_n_pool: usize,
    n_slots_max: usize,
) -> Vec<(usize, usize)> {
    let mut cleared = Vec::new();
    for s in ext_n_pool..n_slots_max {
        let (old_l, old_e) = owner[s];
        if old_l != NONE {
            slot_of[old_l as usize][old_e as usize] = NONE;
            owner[s] = (NONE, NONE);
            last_used[s] = 0;
            cleared.push((old_l as usize, old_e as usize));
        }
    }
    *filled = (*filled).min(ext_n_pool);
    cleared
}

/// Region descriptor of the slot space walked by [`slot_dst_resolve`] (v2 storage-backend
/// abstraction): the dedicated pool `[0, ext_n_pool)` plus up to three extension windows (A/B/C)
/// in one foreign buffer. Generic over the buffer handle type `B` so GPU-free tests can pin the
/// full `(buf, off, addr)` triple with fake handles.
struct SlotSpace<B> {
    pool_buf: B,
    pool_addr: u64,
    ext_buf: Option<B>,
    /// First slot index living in the ext region (the pool boundary).
    ext_n_pool: usize,
    slot_bytes: u64,
    /// Window A device base. Its buffer offset is region-relative (`k * slot_bytes`) — the sole
    /// attach caller passes `off_a = 0`, so that equals a buffer-absolute offset.
    a_base: u64,
    a_n: usize,
    /// Window B: buffer-relative start `b_off`, device base `b_base`.
    b_off: u64,
    b_base: u64,
    b_n: usize,
    /// Window C (XT37): buffer-relative start `c_off`, device base `c_base`.
    c_off: u64,
    c_base: u64,
}

/// Resolves a slot's `(buf, off, addr)` through [`SlotSpace`]. Pure so the window arithmetic is
/// testable without a GPU. Pool and window-A device addresses route through [`slot_addr`] (the
/// canonical two-region primitive); windows B/C carry their own bases.
fn slot_dst_resolve<B: Copy>(space: &SlotSpace<B>, slot: u64) -> (B, u64, u64) {
    // Canonical two-region address: pool and window-A slots share it; B/C compute below.
    let addr = slot_addr(
        space.pool_addr,
        space.a_base,
        space.ext_n_pool,
        slot as u16,
        space.slot_bytes,
    );
    if (slot as usize) < space.ext_n_pool {
        let off = slot * space.slot_bytes;
        (space.pool_buf, off, addr)
    } else {
        let ext = space.ext_buf.expect("extension slot without attach");
        let k = slot - space.ext_n_pool as u64;
        if (k as usize) < space.a_n {
            let off = k * space.slot_bytes;
            (ext, off, addr)
        } else if (k as usize) < space.a_n + space.b_n {
            let k2 = k - space.a_n as u64;
            (
                ext,
                space.b_off + k2 * space.slot_bytes,
                space.b_base + k2 * space.slot_bytes,
            )
        } else {
            // XT37 window C: residual region; reached only after pool+A+B fill.
            let k3 = k - (space.a_n + space.b_n) as u64;
            (
                ext,
                space.c_off + k3 * space.slot_bytes,
                space.c_base + k3 * space.slot_bytes,
            )
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MoeCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub ensure_calls: u64,
    pub miss_runs: u64,
    pub dma_bytes: u64,
    pub dma_s: f64,
    pub lookup_s: f64,
    pub layer_hits: [u64; 40],
    pub layer_misses: [u64; 40],
}

impl Default for MoeCacheStats {
    fn default() -> Self {
        Self {
            hits: 0,
            misses: 0,
            ensure_calls: 0,
            miss_runs: 0,
            dma_bytes: 0,
            dma_s: 0.0,
            lookup_s: 0.0,
            layer_hits: [0; 40],
            layer_misses: [0; 40],
        }
    }
}

impl MoeCacheStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            1.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    pub fn delta(&self, earlier: &MoeCacheStats) -> MoeCacheStats {
        let mut lh = [0u64; 40];
        let mut lm = [0u64; 40];
        for i in 0..40 {
            lh[i] = self.layer_hits[i] - earlier.layer_hits[i];
            lm[i] = self.layer_misses[i] - earlier.layer_misses[i];
        }
        MoeCacheStats {
            hits: self.hits - earlier.hits,
            misses: self.misses - earlier.misses,
            ensure_calls: self.ensure_calls - earlier.ensure_calls,
            miss_runs: self.miss_runs - earlier.miss_runs,
            dma_bytes: self.dma_bytes - earlier.dma_bytes,
            dma_s: self.dma_s - earlier.dma_s,
            lookup_s: self.lookup_s - earlier.lookup_s,
            layer_hits: lh,
            layer_misses: lm,
        }
    }
}

pub(crate) struct CachedLayer {
    ptrs_bar: Buffer,
    pub(crate) host_buf: [vk::Buffer; 3],
    pub(crate) host_off: [u64; 3],
    host_addr: [u64; 3],
    pub(crate) stride: [u64; 3],
}

/// XT28 experiment gate (`MOE_UNIFY_ARENA=1`): the MoeCache pool doubles as the prefill-scratch
/// arena. The load-time head reservation shrinks to a margin, decode slot capacity spans the whole
/// pool, and the prefill scratch is aliased at a fixed offset past the single ring slot.
pub(crate) fn unify_arena() -> bool {
    std::env::var("MOE_UNIFY_ARENA").is_ok_and(|v| v == "1")
}

/// XT28 bisect sub-knob: `MOE_UNIFY_ALIAS=0` keeps the grown pool but allocates the prefill
/// scratch as a separate buffer (tests pool growth without aliasing).
pub(crate) fn unify_alias() -> bool {
    !std::env::var("MOE_UNIFY_ALIAS").is_ok_and(|v| v == "0")
}

/// XT29 experiment: extend the decode expert pool over the prefill scratch (and move the deep-KV
/// slot planes there too). Inert by default; see `MoeCache::attach`.
pub(crate) fn scratch_pool() -> bool {
    std::env::var("MOE_SCRATCH_POOL").ok().as_deref() == Some("1")
}

/// XT30 (`MOE_RING_KEEP`, auto-on since the card-fit work): prefill ring copies land in decode
/// slot layout and the last `n_ring` spilled layers stay registered as resident cache slots after
/// prefill instead of being discarded by `reset_after_prefill`. Requires `MOE_SCRATCH_POOL=1`;
/// registration additionally needs a pool tail free of KV planes (`kv_planes_bytes == 0`) — kept
/// layers register as full 256-expert blocks at the pool head, which with planes present would
/// consume most of the deep region, so those geometries fall back to the wipe. Kept slots are
/// seeded hot but stay evictable: decode traffic that out-freqs the seed wins. `MOE_RING_KEEP=0`
/// disables; unset = auto.
pub(crate) fn ring_keep() -> bool {
    // XT28's arena gate rewrites layer_bytes/n_ring semantics and aliases the scratch out of the
    // pool; it is parked/dead, so the two gates must never combine.
    scratch_pool() && !unify_arena() && std::env::var("MOE_RING_KEEP").ok().as_deref() != Some("0")
}

/// `MOE_PREFILL_RING` depth override — `1`/`2` force the ring depth (clamped to what the pool
/// fits), `0` disables the ring path, unset/`auto`/anything else = capacity-derived. Read once.
fn parse_ring_depth(v: Option<&str>) -> Option<usize> {
    match v {
        Some("0") => Some(0),
        Some("1") => Some(1),
        Some("2") => Some(2),
        _ => None,
    }
}

fn prefill_ring_forced() -> Option<usize> {
    static FORCED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *FORCED.get_or_init(|| parse_ring_depth(std::env::var("MOE_PREFILL_RING").ok().as_deref()))
}

/// Capacity-derived ring depth with the explicit override clamped to it: two slots need two full
/// layers in the usable region, one slot a single layer. Pure so the decision is unit-testable.
fn ring_depth(usable: u64, layer_bytes: u64, forced: Option<usize>) -> usize {
    let derived = if usable >= 2 * layer_bytes {
        2
    } else if usable >= layer_bytes {
        1
    } else {
        0
    };
    match forced {
        Some(f) => derived.min(f),
        None => derived,
    }
}

/// Startup visibility for the ring: depth and its inputs on first use and on every change, plus
/// whether ring-keep registration is feasible (the planes tail blocks it). prefill_ring_info runs
/// per prefill; this keeps the log to one line per state.
fn log_ring_once(depth: usize, usable: u64, layer_bytes: u64, planes: u64) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static LAST: AtomicUsize = AtomicUsize::new(usize::MAX);
    if LAST.swap(depth, Ordering::Relaxed) == depth {
        return;
    }
    let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
    eprintln!(
        "prefill ring: depth={} (usable {:.1} MiB, layer_bytes {:.1} MiB{})",
        depth,
        mib(usable),
        mib(layer_bytes),
        match prefill_ring_forced() {
            Some(f) => format!(", forced {f}"),
            None => String::new(),
        }
    );
    if ring_keep() && planes > 0 {
        eprintln!(
            "prefill ring: ring-keep registration blocked ({:.1} MiB kv planes in pool tail)",
            mib(planes)
        );
    }
}

/// XT30: LRU freq seed for ring-kept slots (decay_freqs halves it every 4096 ensures).
const RING_KEEP_FREQ: u16 = 8;

/// XT31 experiment (`MOE_PRELOAD=1`): harvest prefill routing ids per spilled layer into an
/// accumulator and bulk-preload the top-K profiled experts at decode start. Independent of SP/RK:
/// under ring-keep only the non-resident spilled layers are targeted, and experts that already
/// hold a slot are skipped. Inert by default.
/// XT71 (`MOE_DEVICE_CHECK=1`): device-side residency check replaces the host
/// ids copy + `ensure()` freq counting on the hit path (see `kernels/moe_check.comp`).
/// Default OFF; recordings choose the path at record time from this same latch.
pub(crate) fn device_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MOE_DEVICE_CHECK").ok().as_deref() == Some("1"))
}

/// XT74: freq half-life in round ticks for lazy decay (0 = no decay). Read once.
pub(crate) fn freq_halflife() -> u32 {
    static H: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *H.get_or_init(|| {
        std::env::var("MOE_FREQ_HALFLIFE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(512)
    })
}

/// XT72 v4 `moe_victim` push constants: per-slot owner mirror (host-uploaded),
/// on-device freq/last-touch counters, per-slot recency stamps, victim output
/// buffer, then pool size, mc-tick guard, ring-registration tick, step tick
/// (decay age domain), freq half-life, rotating sample start, victims wanted.
#[repr(C)]
#[derive(Clone, Copy)]
struct VictimArgs {
    owner: u64,
    freq: u64,
    last: u64,
    last_used: u64,
    out: u64,
    n_slots: u32,
    tick_start: u32,
    reg_tick: u32,
    step_tick: u32,
    halflife: u32,
    sample_start: u32,
    n_want: u32,
}
unsafe impl Args for VictimArgs {}

pub(crate) fn preload_on() -> bool {
    std::env::var("MOE_PRELOAD").ok().as_deref() == Some("1")
}

/// XT31: top-K experts per layer to preload (`MOE_PRELOAD_TOPK`, default 64).
fn preload_topk() -> usize {
    std::env::var("MOE_PRELOAD_TOPK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64)
}

/// XT31: per-spilled-layer stride of the ids accumulator in bytes — `pf_max()` × N_USED(8) × 4 B.
/// Calls `pf_max()` directly (same env, default, and bounds asserts) so the stride can never
/// diverge from the chunk size the harvest copies were sized with.
fn ids_acc_stride() -> u64 {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *S.get_or_init(|| crate::decode::pf_max() as u64 * 8 * 4)
}

pub struct MoeCache {
    pool: Buffer,
    pub ids_bar: Buffer,
    pub(crate) copy_cmd: ReusableCmd,
    /// Missed `(layer, expert)` IDs since the last [`take_miss_ids`]; XT8 locality probe, capped.
    miss_ids: std::cell::RefCell<Vec<(u8, u16)>>,
    slot_bytes: u64,
    pub(crate) up_off: u64,
    pub(crate) down_off: u64,
    pub(crate) layers: Vec<Option<CachedLayer>>,
    pub spilled: Vec<usize>,
    pub(crate) n_slots: usize,
    n_slots_max: usize,
    n_slots_deep: usize,
    kv_planes_bytes: u64,
    kv_active: bool,
    pub(crate) filled: usize,
    pub(crate) tick: u64,
    pub(crate) last_used: Vec<u64>,
    pub(crate) owner: Vec<(u16, u16)>,
    /// XT29 (`MOE_SCRATCH_POOL=1`): slots `[ext_n_pool, n_slots_max)` live in a foreign buffer
    /// (the prefill scratch) instead of `pool`; `None` = no extension.
    ext_buf: Option<vk::Buffer>,
    ext_base: u64,
    /// Buffer-relative offset of the ext region's byte 0 (miss DMA via `Recorder::copy_raw`);
    /// set by [`MoeCache::attach`]. The XT29 windowed path keeps it 0 (window A's offset is
    /// region-relative; B/C carry their own bases).
    ext_off: u64,
    ext_n_pool: usize,
    /// XT29 v2 window B: the second extension range `[res_end, planes_start)` (dead fam head).
    ext_a_n: usize,
    ext_b_off: u64,
    ext_b_base: u64,
    ext_b_n: usize,
    /// XT37 (default ON): window C — the residual region `[res_off, res_off+res_sz)`, dead
    /// after the round-1 `HSrc::Chunk` handoff. Highest slot indices; see `attach`.
    ext_c_off: u64,
    ext_c_base: u64,
    ext_c_n: usize,
    /// XT30: one-shot guard for the ring-keep registration log line.
    ring_keep_logged: bool,
    /// XT57: `tick` at the last ring-keep registration; slots whose `last_used`
    /// still equals it were never used since and sort first as victims.
    /// `u64::MAX` disables the tier (no registration / wiped).
    ring_reg_tick: u64,
    /// XT82 (`MOE_PIN_PERMANENT=1`): slot range `[start, end)` of the first
    /// static-pin placement (main-pool slots only). Registrations in this
    /// range survive `reset_after_prefill` (wipe-proof); eviction is unchanged.
    /// Empty (`start == end`) until first placement records it.
    pub(crate) perm_range: (u16, u16),
    /// XT31 (`MOE_PRELOAD=1`): accumulator of harvested prefill routing ids — one `pf_max()*8`
    /// u32 row per spilled layer; `None` when the gate is off. Read by the prefill harvest hook.
    pub(crate) ids_acc: Option<Buffer>,
    pub(crate) ids_acc_stride: u64,
    /// XT31: per-spilled-layer expert-frequency profile folded from the harvested ids. Persists
    /// across requests by design (session prior; see `preload`).
    profile: Vec<[u32; N_EXP]>,
    /// XT31: one-shot guard for the preload log line.
    preload_logged: bool,
    pub(crate) slot_of: Vec<[u16; N_EXP]>,
    pub(crate) freq: Vec<[u16; N_EXP]>,
    /// XT71 device-check buffers (only when `device_check()`): on-device slot map
    /// (slot+1 per layer×expert, 0 = absent) and miss buffer ([count, unique, ids…]),
    /// plus host staging buffers for map upload / miss download. The BAR v1 measured
    /// ~60µs/layer in PCIe atomics/reads — v2 keeps everything GPU-side except the
    /// 400 B miss readback; freq counting stays host-side (see XT72 notes).
    pub(crate) dev_map: Option<Buffer>,
    pub(crate) dev_freq: Option<Buffer>,
    pub(crate) dev_last: Option<Buffer>,
    pub(crate) dev_miss: Option<Buffer>,
    stage_map: Option<Buffer>,
    stage_freq: Option<Buffer>,
    stage_last: Option<Buffer>,
    pub(crate) stage_miss: Option<Buffer>,
    /// XT72 v3: per-slot recency stamps written by the check kernel during dispatch
    /// (the device is the sole per-round writer); the host `last_used` mirror
    /// reconciles via max-merge at eviction (`download_last_used`).
    pub(crate) dev_last_used: Option<Buffer>,
    stage_last_used: Option<Buffer>,
    /// XT72 v4: per-slot owner mirror on device (packed layer<<16|expert,
    /// 0xFFFF_FFFF = free), host-uploaded wholesale when `owner_dirty` — the
    /// victim kernel reads it to score slots by their owner's decayed freq.
    /// `dev_victim`/`stage_victim`: [count, slot…] output of `moe_victim`.
    dev_owner: Option<Buffer>,
    stage_owner: Option<Buffer>,
    pub(crate) owner_dirty: bool,
    dev_victim: Option<Buffer>,
    stage_victim: Option<Buffer>,
    victim_kernel: Option<Kernel>,
    /// XT74: host mirror of device last-touch ticks (step-tick domain), refreshed
    /// by `download_freq` alongside the effective freq mirror.
    last_touch: Vec<[u32; N_EXP]>,
    /// XT74: pending freq seeds (layer, expert, value) applied on device at next
    /// `sync_map` (merged over the downloaded counters, last_touch = sync tick).
    seed_list: Vec<(usize, u16, u32)>,
    /// Host slot_of changed since last device-map sync (upload pending).
    map_dirty: bool,
    /// Host freq seeds/decay changed since last freq upload (v2.1: counters live
    /// on-device; host vec is a mirror refreshed on the miss path).
    freq_dirty: bool,
    /// XT72 v3.1: step tick of the last freq/last download (once-per-round guard:
    /// miss-path victim selection refreshes mirrors at most once per round).
    freq_dl_tick: u32,
    pub stats: MoeCacheStats,
}

impl MoeCache {
    /// Builds a GPU MoE LRU cache if any trunk layer (`0..layers.len()`) has its routed experts
    /// in `Heap::Host`. Leaves `head_reserve + DEVICE_KEEP` bytes free in `Heap::Device`.
    /// When `kv_planes_bytes > 0`, reserves that many bytes at the tail of `pool` for KV slot
    /// planes whenever `set_kv_active(true)` is enabled.
    pub(crate) fn new(
        gpu: &Gpu,
        dw: &DeviceWeights,
        layers: &mut [Layer],
        head_reserve: u64,
        kv_planes_bytes: u64,
    ) -> Result<Option<MoeCache>> {
        let mut spilled = Vec::new();
        let mut slot_bytes = 0u64;
        let mut up_off = 0u64;
        let mut down_off = 0u64;

        let mut layer_entries: Vec<Option<CachedLayer>> = (0..layers.len()).map(|_| None).collect();

        for il in 0..layers.len() {
            let Some(tg) = dw.get(&format!("blk.{il}.ffn_gate_exps.weight")) else {
                continue;
            };
            if tg.heap != Heap::Host {
                continue;
            }
            let tu = dw
                .get(&format!("blk.{il}.ffn_up_exps.weight"))
                .expect("ffn_up_exps");
            let td = dw
                .get(&format!("blk.{il}.ffn_down_exps.weight"))
                .expect("ffn_down_exps");

            let sg = tg.bytes / N_EXPERT;
            let su = tu.bytes / N_EXPERT;
            let sd = td.bytes / N_EXPERT;
            let sb = (sg + su + sd).next_multiple_of(256);
            if slot_bytes == 0 {
                slot_bytes = sb;
                up_off = sg;
                down_off = sg + su;
            } else {
                assert_eq!(slot_bytes, sb, "uniform MoE expert slot size");
            }

            let ptrs_bar = gpu.buffer(Heap::Bar, 3 * N_EXPERT * 8)?;
            let mut cl = CachedLayer {
                ptrs_bar,
                host_buf: [
                    dw.arenas[tg.arena].buffer.buf,
                    dw.arenas[tu.arena].buffer.buf,
                    dw.arenas[td.arena].buffer.buf,
                ],
                host_off: [tg.offset, tu.offset, td.offset],
                host_addr: [tg.addr, tu.addr, td.addr],
                stride: [sg, su, sd],
            };
            Self::init_ptrs(&mut cl);

            // Point the layer's routed expert matrices at the BAR pointer tables (`stride = 0`).
            let paddr = cl.ptrs_bar.addr;
            layers[il].moe.gate.addr = paddr;
            layers[il].moe.gate.stride = 0;
            layers[il].moe.up.addr = paddr + (N_EXPERT * 8);
            layers[il].moe.up.stride = 0;
            layers[il].moe.down.addr = paddr + 2 * (N_EXPERT * 8);
            layers[il].moe.down.stride = 0;

            layer_entries[il] = Some(cl);
            spilled.push(il);
        }

        if spilled.is_empty() {
            return Ok(None);
        }

        let avail = crate::budget::pool_avail(gpu, head_reserve)?;
        let max_experts = (spilled.len() * N_EXP) as u64;
        let kv_planes_bytes = kv_planes_bytes.next_multiple_of(256);
        let mut n_slots_max = (avail / slot_bytes)
            .min(max_experts)
            .min(u16::MAX as u64 - 1) as usize;
        // XT6 measurement knob (WIP, uncommitted): cap the pool to simulate a promotion's slot loss.
        if let Ok(cap) = std::env::var("MOE_SLOTS_MAX") {
            // Review F4: an unparseable cap is ignored (like the other knobs), not a panic.
            if let Ok(c) = cap.parse::<usize>() {
                n_slots_max = n_slots_max.min(c);
            }
        }
        let pool_bytes = (n_slots_max as u64 * slot_bytes).max(kv_planes_bytes);
        let n_slots_deep = ((pool_bytes.saturating_sub(kv_planes_bytes)) / slot_bytes)
            .min(n_slots_max as u64) as usize;
        if n_slots_max < 32 || avail < kv_planes_bytes || n_slots_deep < 32 {
            for cl in layer_entries.into_iter().flatten() {
                gpu.free(cl.ptrs_bar);
            }
            return Ok(None);
        }

        let pool = gpu.buffer(Heap::Device, pool_bytes)?;
        let ids_bar = gpu.buffer(Heap::Host, 128)?;
        // XT71 v2: device-check buffers on-device (Heap::Device); host staging buffers
        // for the batched map upload / miss download. Map starts dirty (first sync
        // uploads the all-absent map).
        let (dev_map, dev_freq, dev_last, dev_miss, stage_map, stage_freq, stage_last, stage_miss) =
            if device_check() {
                let n = layers.len() as u64 * N_EXP as u64;
                let map = gpu.buffer(Heap::Device, n * 4)?;
                let freq = gpu.buffer(Heap::Device, n * 4)?;
                let last = gpu.buffer(Heap::Device, n * 4)?;
                // Review fix (same class as dc45d2f): the check kernel
                // read-modify-writes freq/last — uninitialized contents would
                // decay-seed victim keys with garbage until overwritten.
                // Zero-fill at allocation (masked today by driver zeroing).
                gpu.once(|r| {
                    r.fill(&freq, 0, n * 4, 0);
                    r.fill(&last, 0, n * 4, 0);
                })?;
                let miss = gpu.buffer(Heap::Device, 4 * 100)?;
                let mut smap = gpu.buffer(Heap::Host, n * 4)?;
                unsafe { smap.bytes_mut() }.fill(0);
                let sfreq = gpu.buffer(Heap::Host, n * 4)?;
                let slast = gpu.buffer(Heap::Host, n * 4)?;
                let smiss = gpu.buffer(Heap::Host, 4 * 100)?;
                (
                    Some(map),
                    Some(freq),
                    Some(last),
                    Some(miss),
                    Some(smap),
                    Some(sfreq),
                    Some(slast),
                    Some(smiss),
                )
            } else {
                (None, None, None, None, None, None, None, None)
            };
        // XT72 v3: per-slot recency buffer — written by the check kernel (word-9 tick),
        // downloaded to the host mirror only at eviction. Sized to the pre-extension
        // pool; `attach` reallocates it once extension slots are known.
        let (dev_last_used, stage_last_used) = if device_check() {
            let n = (n_slots_max as u64) * 4;
            let dev = gpu.buffer(Heap::Device, n)?;
            // v3 review fix: the kernel is the sole writer and stamps max-merge into
            // the host mirror — uninitialized contents would resurrect as immortal
            // recency. Zero-fill at allocation (attach re-zeroes after realloc too).
            gpu.once(|r| r.fill(&dev, 0, n, 0))?;
            (Some(dev), Some(gpu.buffer(Heap::Host, n)?))
        } else {
            (None, None)
        };
        // XT72 v4: victim-selection buffers + kernel. Owner mirror sized to the
        // pre-extension pool like dev_last_used (`attach` grows both); the victim
        // output is fixed-size ([count, 32 slots]).
        let (dev_owner, stage_owner, dev_victim, stage_victim, victim_kernel) = if device_check() {
            let n = (n_slots_max as u64) * 4;
            (
                Some(gpu.buffer(Heap::Device, n)?),
                Some(gpu.buffer(Heap::Host, n)?),
                Some(gpu.buffer(Heap::Device, 33 * 4)?),
                Some(gpu.buffer(Heap::Host, 33 * 4)?),
                Some(gpu.kernel("moe_victim", kernels::MOE_VICTIM, 32, &[])?),
            )
        } else {
            (None, None, None, None, None)
        };
        let copy_cmd = gpu.reusable()?;
        // XT31: ids accumulator for the prefill-routing harvest (gate read once at load). Bar is
        // preferred (device-local writes); a Host/GTT fallback keeps an exotic heap setup a no-op
        // instead of failing the load.
        let ids_acc = if preload_on() && !spilled.is_empty() {
            let bytes = spilled.len() as u64 * ids_acc_stride();
            match gpu.buffer(Heap::Bar, bytes) {
                Ok(b) => Some(b),
                Err(_) => gpu.buffer(Heap::Host, bytes).ok(),
            }
        } else {
            None
        };
        let profile = vec![[0u32; N_EXP]; spilled.len()];

        eprintln!(
            "moe_cache: {} spilled layers ({:?}), {} slots ({:.1} MiB in VRAM, aged LFU{})",
            spilled.len(),
            spilled,
            n_slots_max,
            pool_bytes as f64 / (1024.0 * 1024.0),
            if kv_planes_bytes > 0 {
                format!(
                    ", {} slots when KV shared ({:.1} MiB)",
                    n_slots_deep,
                    kv_planes_bytes as f64 / (1024.0 * 1024.0)
                )
            } else {
                String::new()
            }
        );

        if unify_arena() {
            eprintln!(
                "MOE_UNIFY_ARENA: pool @ 0x{:x} {:.1} MiB; kv planes base = pool+{:.1} MiB; deep slot end = pool+{:.1} MiB",
                pool.addr,
                pool_bytes as f64 / (1024.0 * 1024.0),
                (pool_bytes - kv_planes_bytes) as f64 / (1024.0 * 1024.0),
                (n_slots_deep as u64 * slot_bytes) as f64 / (1024.0 * 1024.0),
            );
        }
        Ok(Some(MoeCache {
            pool,
            ids_bar,
            copy_cmd,
            slot_bytes,
            up_off,
            down_off,
            layers: layer_entries,
            spilled,
            n_slots: n_slots_max,
            n_slots_max,
            n_slots_deep,
            kv_planes_bytes,
            kv_active: false,
            filled: 0,
            tick: 0,
            last_used: vec![0u64; n_slots_max],
            owner: vec![(NONE, NONE); n_slots_max],
            ext_buf: None,
            ext_base: 0,
            ext_off: 0,
            ext_n_pool: n_slots_max,
            ext_a_n: 0,
            ext_b_off: 0,
            ext_b_base: 0,
            ext_b_n: 0,
            ext_c_off: 0,
            ext_c_base: 0,
            ext_c_n: 0,
            ring_keep_logged: false,
            ring_reg_tick: u64::MAX,
            perm_range: (0, 0),
            ids_acc,
            ids_acc_stride: ids_acc_stride(),
            profile,
            preload_logged: false,
            slot_of: vec![[NONE; N_EXP]; layers.len()],
            freq: vec![[0u16; N_EXP]; layers.len()],
            dev_map,
            dev_freq,
            dev_last,
            dev_miss,
            stage_map,
            stage_freq,
            stage_last,
            stage_miss,
            dev_last_used,
            stage_last_used,
            dev_owner,
            stage_owner,
            owner_dirty: true,
            dev_victim,
            stage_victim,
            victim_kernel,
            map_dirty: true,
            freq_dirty: true,
            freq_dl_tick: 0,
            last_touch: vec![[0u32; N_EXP]; layers.len()],
            seed_list: Vec::new(),
            stats: MoeCacheStats::default(),
            miss_ids: std::cell::RefCell::new(Vec::new()),
        }))
    }

    pub(crate) fn kv_planes_base(&self) -> u64 {
        self.pool.addr + self.pool.size - self.kv_planes_bytes
    }

    pub(crate) fn kv_active(&self) -> bool {
        self.kv_active
    }

    pub(crate) fn active_slots(&self) -> (usize, usize) {
        (self.n_slots, self.n_slots_max)
    }

    pub(crate) fn memory_bytes(&self) -> (u64, u64, u64) {
        let ptrs_bar: u64 = self
            .layers
            .iter()
            .flatten()
            .map(|cl| cl.ptrs_bar.size)
            .sum();
        (self.pool.size, ptrs_bar, self.ids_bar.size)
    }

    /// Review R1-1/R1-5: undo one pin registration after a failed placement DMA — clears
    /// slot_of/map/owner and points the expert back at its host bytes, so the next snapshot
    /// sees the slot as clobbered and re-DMA's it (the log-only path left garbage registered).
    pub(crate) fn unplace_pin(&mut self, slot: u16, il: usize, e: u16) {
        self.slot_of[il][e as usize] = NONE;
        self.map_set(il, e as usize, 0);
        if let Some(cl) = self.layers[il].as_mut() {
            let oe = e as u64;
            Self::write_expert_ptrs(
                cl,
                e as usize,
                [
                    cl.host_addr[0] + oe * cl.stride[0],
                    cl.host_addr[1] + oe * cl.stride[1],
                    cl.host_addr[2] + oe * cl.stride[2],
                ],
            );
        }
        self.owner[slot as usize] = (NONE, NONE);
        self.owner_dirty = true;
    }

    pub(crate) fn set_kv_active(&mut self, active: bool) {
        if self.kv_planes_bytes == 0 || self.kv_active == active {
            return;
        }
        self.kv_active = active;
        if active {
            for s in self.n_slots_deep..self.n_slots_max {
                let (old_l, old_e) = self.owner[s];
                if old_l != NONE {
                    self.slot_of[old_l as usize][old_e as usize] = NONE;
                    self.map_set(old_l as usize, old_e as usize, 0);
                    let old_cl = self.layers[old_l as usize].as_mut().unwrap();
                    let oe = old_e as u64;
                    Self::write_expert_ptrs(
                        old_cl,
                        old_e as usize,
                        [
                            old_cl.host_addr[0] + oe * old_cl.stride[0],
                            old_cl.host_addr[1] + oe * old_cl.stride[1],
                            old_cl.host_addr[2] + oe * old_cl.stride[2],
                        ],
                    );
                    self.owner[s] = (NONE, NONE);
                    self.owner_dirty = true;
                    self.last_used[s] = 0;
                }
            }
            self.n_slots = self.n_slots_deep;
            self.filled = self.filled.min(self.n_slots_deep);
        } else {
            self.n_slots = self.n_slots_max;
        }
    }

    fn init_ptrs(cl: &mut CachedLayer) {
        let ptr = unsafe { cl.ptrs_bar.bytes_mut().as_mut_ptr() as *mut u64 };
        unsafe {
            for k in 0..3 {
                let base = cl.host_addr[k];
                let st = cl.stride[k];
                let off = k * N_EXP;
                for e in 0..N_EXP {
                    ptr.add(off + e).write_volatile(base + (e as u64) * st);
                }
            }
        }
    }

    /// XT71: mirror one slot_of entry into the device map (slot+1, 0 = absent).
    /// No-op unless the device-check path is allocated.
    pub(crate) fn map_set(&mut self, _il: usize, _e: usize, _slot_plus1: u32) {
        // v2: host slot_of stays authoritative; the device map is rebuilt from it
        // by sync_map() at the next decode sync point (batched, dirty-gated).
        self.map_dirty = true;
    }

    /// XT71: mark one layer's device map row stale (slot_of wipe mirror).
    pub(crate) fn map_clear_layer(&mut self, _il: usize) {
        self.map_dirty = true;
    }

    /// XT71 v2.1: host vec seeds already written at call sites; queue the seed for
    /// merge into the device counters at the next `sync_map`.
    pub(crate) fn freq_seed(&mut self, il: usize, e: usize, v: u32) {
        self.seed_list.push((il, e as u16, v));
        self.freq_dirty = true;
    }

    /// XT71 v2: upload the slot map (slot+1 per layer×expert) to device memory when
    /// dirty. Only spilled layers' rows are rebuilt (others stay all-absent zero in
    /// staging); the whole staging buffer uploads in one copy. Caller context: GPU
    /// idle at a step boundary, so the synchronous copy cannot race check kernels.
    pub(crate) fn sync_map(&mut self, gpu: &Gpu, tick: u32) -> Result<()> {
        if !self.map_dirty && !self.freq_dirty && self.seed_list.is_empty() && !self.owner_dirty {
            return Ok(());
        }
        if self.dev_map.is_none() || self.stage_map.is_none() {
            self.map_dirty = false;
            self.freq_dirty = false;
            self.seed_list.clear();
            return Ok(());
        }
        // XT72 v4: owner mirror rides along with the batched sync (own submit;
        // dirty only after host alloc/register/invalidate mutations).
        self.upload_owner(gpu)?;
        let (dev_buf, stage_buf, size) = (
            self.dev_map.as_ref().unwrap().buf,
            self.stage_map.as_ref().unwrap().buf,
            self.stage_map.as_ref().unwrap().size,
        );
        let do_freq = (self.freq_dirty || !self.seed_list.is_empty())
            && self.dev_freq.is_some()
            && self.stage_freq.is_some()
            && self.dev_last.is_some()
            && self.stage_last.is_some();
        if do_freq {
            // Refresh mirrors from device first (kernel increments since last sync),
            // then merge pending seeds into the staging buffers before upload.
            self.download_freq(gpu, tick)?;
            let sfreq = self.stage_freq.as_mut().unwrap();
            let slast = self.stage_last.as_mut().unwrap();
            let fb = unsafe { sfreq.bytes_mut() };
            let lb = unsafe { slast.bytes_mut() };
            for &(il, e, v) in &self.seed_list {
                let off = (il * N_EXP + e as usize) * 4;
                fb[off..off + 4].copy_from_slice(&v.to_le_bytes());
                lb[off..off + 4].copy_from_slice(&tick.to_le_bytes());
                self.freq[il][e as usize] = v.min(u16::MAX as u32) as u16;
                self.last_touch[il][e as usize] = tick;
            }
        }
        if self.map_dirty {
            let stage = self.stage_map.as_mut().unwrap();
            let bytes = unsafe { stage.bytes_mut() };
            for idx in 0..self.spilled.len() {
                let il = self.spilled[idx];
                for e in 0..N_EXP {
                    let v = match self.slot_of[il][e] {
                        NONE => 0u32,
                        s => s as u32 + 1,
                    };
                    let off = (il * N_EXP + e) * 4;
                    bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        let (freq_dev_buf, freq_stage_buf, last_dev_buf, last_stage_buf) = if do_freq {
            (
                self.dev_freq.as_ref().unwrap().buf,
                self.stage_freq.as_ref().unwrap().buf,
                self.dev_last.as_ref().unwrap().buf,
                self.stage_last.as_ref().unwrap().buf,
            )
        } else {
            (dev_buf, stage_buf, dev_buf, stage_buf)
        };
        let (md, fd) = (self.map_dirty, do_freq);
        gpu.run_reusable(&self.copy_cmd, |r| {
            r.cat = gpu::DmaCat::Moe;
            if md {
                r.copy_raw(stage_buf, 0, dev_buf, 0, size);
            }
            if fd {
                r.copy_raw(freq_stage_buf, 0, freq_dev_buf, 0, size);
                r.copy_raw(last_stage_buf, 0, last_dev_buf, 0, size);
            }
            r.barrier();
        })?;
        self.map_dirty = false;
        self.freq_dirty = false;
        self.seed_list.clear();
        Ok(())
    }

    /// XT74: refresh host mirrors from on-device counters, applying lazy decay:
    /// host freq = raw >> (age/halflife) with age in step ticks. No-op when not gated.
    fn download_freq(&mut self, gpu: &Gpu, tick: u32) -> Result<()> {
        if tick == self.freq_dl_tick {
            return Ok(()); // already refreshed this round (per-layer miss calls share it)
        }
        let (Some(devf), Some(devl), Some(sf), Some(sl)) = (
            &self.dev_freq,
            &self.dev_last,
            &mut self.stage_freq,
            &mut self.stage_last,
        ) else {
            return Ok(());
        };
        let out_f = unsafe { sf.bytes_mut() };
        gpu.download(devf, 0, out_f)?;
        let out_l = unsafe { sl.bytes_mut() };
        gpu.download(devl, 0, out_l)?;
        let hl = freq_halflife();
        for il in 0..self.freq.len() {
            for e in 0..N_EXP {
                let off = (il * N_EXP + e) * 4;
                let raw = u32::from_le_bytes(out_f[off..off + 4].try_into().unwrap());
                let last = u32::from_le_bytes(out_l[off..off + 4].try_into().unwrap());
                self.last_touch[il][e] = last;
                let sh = tick.wrapping_sub(last).checked_div(hl).unwrap_or(0);
                let eff = if sh >= 32 { 0 } else { raw >> sh };
                self.freq[il][e] = eff.min(u16::MAX as u32) as u16;
            }
        }
        self.freq_dl_tick = tick;
        Ok(())
    }

    /// XT72 v3: refresh the host `last_used` mirror from the per-slot stamps the check
    /// kernel wrote during dispatch. The device is the sole writer while the GPU runs;
    /// host writes (alloc, registration, toggle, invalidate) live in the mirror and
    /// survive via max-merge — every stamp is a monotone tick, so the max is the true
    /// last use. XT72 v4: called only on the miss path when the device victim
    /// list runs short and the host picker takes over.
    fn download_last_used(&mut self, gpu: &Gpu) -> Result<()> {
        let (Some(dev), Some(stage)) = (&self.dev_last_used, &mut self.stage_last_used) else {
            return Ok(());
        };
        let out = unsafe { stage.bytes_mut() };
        gpu.download(dev, 0, out)?;
        for (i, m) in self.last_used.iter_mut().enumerate() {
            let d = u32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap()) as u64;
            if d > *m {
                *m = d;
            }
        }
        Ok(())
    }

    /// XT72 v4: upload the host owner vec (packed layer<<16|expert) to its device
    /// mirror when host mutations changed it. Wholesale only — the host is the
    /// sole writer of `owner`, so no merge semantics are needed.
    fn upload_owner(&mut self, gpu: &Gpu) -> Result<()> {
        if !self.owner_dirty {
            return Ok(());
        }
        let (Some(dev), Some(stage)) = (&self.dev_owner, &mut self.stage_owner) else {
            self.owner_dirty = false;
            return Ok(());
        };
        let bytes = unsafe { stage.bytes_mut() };
        for (i, &(ol, oe)) in self.owner.iter().enumerate() {
            let v = if ol == NONE {
                0xFFFF_FFFFu32
            } else {
                ((ol as u32) << 16) | oe as u32
            };
            bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let n = (self.owner.len() as u64) * 4;
        gpu.once(|r| r.copy(stage, 0, dev, 0, n))?;
        self.owner_dirty = false;
        Ok(())
    }

    /// XT72 v4: pick up to `n_want` victims on-device (sampled aged-LFU over the
    /// device mirrors, host `pick_victim` semantics). Returns fewer (possibly
    /// none) when the kernel is unavailable; the caller falls back to the host
    /// picker with refreshed mirrors. One dispatch + 132 B readback replaces the
    /// v3 miss-path mirror downloads (freq + last + last_used, ~124 KiB).
    fn pick_victims_dev(
        &mut self,
        gpu: &Gpu,
        tick_start: u64,
        step_tick: u32,
        n_want: usize,
    ) -> Result<([u16; 32], usize)> {
        self.upload_owner(gpu)?;
        let (
            Some(kernel),
            Some(dev_owner),
            Some(dev_freq),
            Some(dev_last),
            Some(dev_last_used),
            Some(dev_victim),
            Some(stage_victim),
        ) = (
            &self.victim_kernel,
            &self.dev_owner,
            &self.dev_freq,
            &self.dev_last,
            &self.dev_last_used,
            &self.dev_victim,
            &self.stage_victim,
        )
        else {
            return Ok(([0u16; 32], 0));
        };
        let n_slots = self.n_slots.max(1);
        let sample_start = (self.tick.wrapping_mul(7919) % n_slots as u64) as u32;
        let args = VictimArgs {
            owner: dev_owner.addr,
            freq: dev_freq.addr,
            last: dev_last.addr,
            last_used: dev_last_used.addr,
            out: dev_victim.addr,
            n_slots: n_slots as u32,
            tick_start: tick_start as u32,
            reg_tick: self.ring_reg_tick as u32,
            step_tick,
            halflife: freq_halflife(),
            sample_start,
            n_want: n_want.min(32) as u32,
        };
        gpu.once(|r| {
            r.dispatch(kernel, [1, 1, 1], &args);
            r.barrier();
            r.copy(dev_victim, 0, stage_victim, 0, 33 * 4);
        })?;
        let out = unsafe { self.stage_victim.as_mut().unwrap().bytes_mut() };
        let rd = |i: usize| u32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap());
        let n = (rd(0) as usize).min(n_want).min(32);
        let mut out = [0u16; 32];
        let mut k = 0usize;
        for i in 0..n {
            let s = rd(1 + i) as u16;
            if (s as usize) < n_slots {
                out[k] = s;
                k += 1;
            }
        }
        Ok((out, k))
    }

    #[inline]
    pub(crate) fn write_expert_ptrs(cl: &mut CachedLayer, e: usize, addrs: [u64; 3]) {
        let ptr = unsafe { cl.ptrs_bar.bytes_mut().as_mut_ptr() as *mut u64 };
        unsafe {
            ptr.add(e).write_volatile(addrs[0]);
            ptr.add(N_EXP + e).write_volatile(addrs[1]);
            ptr.add(2 * N_EXP + e).write_volatile(addrs[2]);
        }
    }

    fn pick_victim(&mut self, tick_start: u64) -> u16 {
        // Sampled aged-LFU: probe 16 slots from a rotating offset and take the
        // minimum (freq, last_used) among them; fall back to the full scan only
        // if every sampled slot was touched this round. Eviction quality is
        // statistical (post-decay freqs cluster at 0-2, so a sample almost
        // always contains a minimum); measured lookup cost was already noise,
        // this bounds the worst case at O(16) instead of O(n_slots).
        // XT57 victim key: (never-used-since-registration tier, freq, last_used).
        // Seed-freq-8 kept experts that decode never routed sort below every
        // earned slot, so the first-touch storm evicts prefill leftovers before
        // working L15/L19 entries. Tier collapses to plain aged-LFU once every
        // occupied slot has been used (or ring-keep is off: reg tick = MAX).
        let key = |i: usize| -> Option<(u8, u16, u64)> {
            if self.last_used[i] > tick_start {
                return None;
            }
            let (ol, oe) = self.owner[i];
            let f = if ol == NONE {
                0
            } else {
                self.freq[ol as usize][oe as usize]
            };
            let tier = if self.last_used[i] == self.ring_reg_tick {
                0
            } else {
                1
            };
            Some((tier, f, self.last_used[i]))
        };
        let n = self.n_slots.max(1);
        let mut best_slot = 0u16;
        let mut best_key = (u8::MAX, u16::MAX, u64::MAX);
        let mut found = false;
        let start = (self.tick as usize).wrapping_mul(7919);
        for k in 0..16.min(n) {
            let i = (start + k * 45) % n;
            if let Some(key) = key(i)
                && key < best_key
            {
                best_key = key;
                best_slot = i as u16;
                found = true;
            }
        }
        if !found {
            for i in 0..n {
                if let Some(key) = key(i)
                    && key < best_key
                {
                    best_key = key;
                    best_slot = i as u16;
                }
            }
        }
        best_slot
    }

    fn decay_freqs(&mut self, gpu: &Gpu) -> Result<()> {
        let _ = gpu;
        if self.dev_freq.is_some() {
            // XT74 lazy decay: effective values are computed at touch/victim time
            // from (freq, last_touch, now) — no batch pass needed on-device path.
            return Ok(());
        }
        for &il in &self.spilled {
            for f in &mut self.freq[il] {
                *f >>= 1;
            }
        }
        Ok(())
    }

    /// Reads `n_ids` u32 expert indices from `ids_bar` and ensures every unique expert for
    /// `layer_idx` is cached in `pool`, DMA-ing any misses from `Heap::Host` and updating `ptrs_bar`.
    pub fn ensure(&mut self, gpu: &Gpu, layer_idx: usize, n_ids: usize) -> Result<()> {
        let t_lk = Instant::now();
        self.stats.ensure_calls += 1;
        if self.stats.ensure_calls.is_multiple_of(4096) {
            self.decay_freqs(gpu)?;
        }
        let mut seen = [0u64; 4];
        let mut uniq = [0u16; 32];
        let mut n_uniq = 0usize;
        let ids_ptr = unsafe { self.ids_bar.bytes_mut().as_ptr() as *const u32 };
        for i in 0..n_ids {
            let e = unsafe { ids_ptr.add(i).read_volatile() } as usize;
            if e < N_EXP {
                let w = e >> 6;
                let bit = 1u64 << (e & 63);
                if (seen[w] & bit) == 0 {
                    seen[w] |= bit;
                    uniq[n_uniq] = e as u16;
                    n_uniq += 1;
                }
            }
        }

        let tick_start = self.tick;
        let mut miss_experts = [0u16; 32];
        let mut n_miss_exp = 0usize;
        // Pass 1: process all hits first so active experts cannot be evicted in this round.
        for &e in &uniq[..n_uniq] {
            self.tick += 1;
            let t = self.tick;
            self.freq[layer_idx][e as usize] = self.freq[layer_idx][e as usize].saturating_add(1);
            let s = self.slot_of[layer_idx][e as usize];
            if s != NONE {
                self.stats.hits += 1;
                if layer_idx < 40 {
                    self.stats.layer_hits[layer_idx] += 1;
                }
                self.last_used[s as usize] = t;
            } else {
                self.stats.misses += 1;
                if layer_idx < 40 {
                    self.stats.layer_misses[layer_idx] += 1;
                }
                miss_experts[n_miss_exp] = e;
                n_miss_exp += 1;
                let mut log = self.miss_ids.borrow_mut();
                if log.len() < 512 {
                    log.push((layer_idx as u8, e));
                }
            }
        }

        self.alloc_misses(
            gpu,
            layer_idx,
            &miss_experts[..n_miss_exp],
            tick_start,
            u32::MAX, // XT72 v4: legacy path has no step tick — sentinel disables device victims
            t_lk,
        )
    }

    /// Pass 2 (shared by `ensure` and the XT71 device-check path): allocate or evict
    /// victims (skipping slots touched >= tick_start), DMA the misses in.
    fn alloc_misses(
        &mut self,
        gpu: &Gpu,
        layer_idx: usize,
        miss_experts: &[u16],
        tick_start: u64,
        step_tick: u32,
        t_lk: Instant,
    ) -> Result<()> {
        // XT72 v4: when the pool cannot absorb every miss from free slots, pick
        // the eviction victims on-device up front (one dispatch, internal
        // exclusion); the loop below consumes them in order. `step_tick` is the
        // XT74 decay clock (u32::MAX sentinel on the legacy ensure() path).
        let free = self.n_slots.saturating_sub(self.filled);
        let mut dev_victims = [0u16; 32];
        let mut dev_victims_n = 0usize;
        if device_check() && self.victim_kernel.is_some() && step_tick != u32::MAX {
            let want = miss_experts.len().saturating_sub(free);
            if want > 0 {
                let (v, n) = self.pick_victims_dev(gpu, tick_start, step_tick, want)?;
                dev_victims = v;
                dev_victims_n = n;
            }
        }
        let mut dev_victim_i = 0usize;
        let mut mirrors_refreshed = false;
        let mut misses = [(0u16, 0u16); 32];
        for (idx, &e) in miss_experts.iter().enumerate() {
            // XT72 v3: under the device-check gate the round tick advances once per
            // step/window call (step-buffer word 9) and every layer shares it — alloc
            // stamps reuse that value instead of advancing per miss, so the victim
            // guard window (tick_start = tick - 1) also protects this round's kernel
            // stamps across layers. Legacy mode keeps the per-miss advance.
            let t = if device_check() {
                self.tick
            } else {
                self.tick += 1;
                self.tick
            };
            let slot = if self.filled < self.n_slots {
                let s = self.filled as u16;
                self.filled += 1;
                s
            } else if dev_victim_i < dev_victims_n {
                let s = dev_victims[dev_victim_i];
                dev_victim_i += 1;
                s
            } else {
                // XT72 v4 fallback: device list exhausted/unavailable — refresh
                // the host mirrors once, then the host picker (v3 behavior).
                if device_check() && !mirrors_refreshed {
                    mirrors_refreshed = true;
                    // Review fix: on the legacy ensure() path step_tick is the
                    // u32::MAX sentinel — downloading with it would decay every
                    // mirrored freq to 0 (and latch freq_dl_tick to MAX).
                    // Skip only the freq download there; last_used still merges.
                    if self.dev_freq.is_some() && step_tick != u32::MAX {
                        self.download_freq(gpu, step_tick)?;
                    }
                    if self.dev_last_used.is_some() {
                        self.download_last_used(gpu)?;
                    }
                }
                self.pick_victim(tick_start)
            };
            let (old_l, old_e) = self.owner[slot as usize];
            if old_l != NONE {
                self.slot_of[old_l as usize][old_e as usize] = NONE;
                self.map_set(old_l as usize, old_e as usize, 0);
                let old_cl = self.layers[old_l as usize].as_mut().unwrap();
                let oe = old_e as u64;
                Self::write_expert_ptrs(
                    old_cl,
                    old_e as usize,
                    [
                        old_cl.host_addr[0] + oe * old_cl.stride[0],
                        old_cl.host_addr[1] + oe * old_cl.stride[1],
                        old_cl.host_addr[2] + oe * old_cl.stride[2],
                    ],
                );
            }
            self.owner[slot as usize] = (layer_idx as u16, e);
            self.owner_dirty = true;
            self.slot_of[layer_idx][e as usize] = slot;
            self.map_set(layer_idx, e as usize, slot as u32 + 1);
            self.last_used[slot as usize] = t;

            let (_, _, dst_base) = self.slot_dst(slot as u64);
            let cl = self.layers[layer_idx].as_mut().unwrap();
            Self::write_expert_ptrs(
                cl,
                e as usize,
                [dst_base, dst_base + self.up_off, dst_base + self.down_off],
            );
            misses[idx] = (e, slot);
        }
        let n_miss = miss_experts.len();
        self.stats.lookup_s += t_lk.elapsed().as_secs_f64();

        if n_miss > 0 {
            let t_dma = Instant::now();
            self.stats.miss_runs += 1;
            let cl = self.layers[layer_idx].as_ref().unwrap();
            let offs = [0u64, self.up_off, self.down_off];
            // XT29: a miss may live in the pool or in the scratch extension.
            let exp_bytes = cl.stride[0] + cl.stride[1] + cl.stride[2];
            self.stats.dma_bytes += (n_miss as u64) * exp_bytes;
            gpu.run_reusable(&self.copy_cmd, |r| {
                r.cat = gpu::DmaCat::Moe; // XT39 ledger (per-miss path)
                for &(e, slot) in &misses[..n_miss] {
                    let (buf, dst_base, _) = self.slot_dst(slot as u64);
                    let eu = e as u64;
                    for k in 0..3 {
                        let sz = cl.stride[k];
                        r.copy_raw(
                            cl.host_buf[k],
                            cl.host_off[k] + eu * sz,
                            buf,
                            dst_base + offs[k],
                            sz,
                        );
                    }
                }
                r.barrier();
            })?;
            self.stats.dma_s += t_dma.elapsed().as_secs_f64();
        }
        Ok(())
    }
    /// XT71 v2 (XT72 v3.1 hybrid): the route chunk copies the miss buffer into host
    /// staging in-flight (like `ids_bar` always was), so this is a RAM parse after
    /// the route chunk's fence wait — no extra download sync on the miss path.
    /// Hit counts derive from `n_uniq`.
    pub(crate) fn dev_misses(&mut self) -> ([u16; 32], usize, usize) {
        let mut arr = [0u16; 32];
        let Some(stage) = &mut self.stage_miss else {
            return (arr, 0, 0);
        };
        let out = unsafe { stage.bytes_mut() };
        let rd = |i: usize| u32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap());
        let n_miss = (rd(0) as usize).min(32);
        let n_uniq = (rd(1) as usize).min(32);
        for i in 0..n_miss {
            arr[i] = rd(2 + i) as u16;
        }
        (arr, n_miss, n_uniq)
    }

    /// XT71 device-check path (XT72 v3): `miss_ids`/`n_uniq` come from `dev_misses`; the
    /// check kernel counts freq and stamps per-slot recency on-device, so the host only
    /// derives hit counts here — no per-hit loop. Allocation shares pass 2 with `ensure`.
    pub(crate) fn ensure_misses(
        &mut self,
        gpu: &Gpu,
        layer_idx: usize,
        miss_ids: &[u16],
        n_uniq: usize,
        tick: u32,
    ) -> Result<()> {
        self.stats.ensure_calls += 1;
        if self.stats.ensure_calls.is_multiple_of(4096) {
            self.decay_freqs(gpu)?;
        }
        // Host slot_of is authoritative: drop any kernel-reported miss that is
        // actually resident (stale mirror entry) so allocation never duplicates.
        let mut filt = [0u16; 32];
        let mut n_filt = 0usize;
        for &e in miss_ids {
            if self.slot_of[layer_idx][e as usize] == NONE {
                filt[n_filt] = e;
                n_filt += 1;
            }
        }
        let miss_ids = &filt[..n_filt];
        // XT72 v3: the kernel stamped this round's hits with the current `tick` (word 9),
        // and `alloc_misses` no longer advances `tick` under the gate, so every layer of
        // the round shares one stamp value — the victim guard opens one tick below it.
        let tick_start = self.tick.saturating_sub(1);
        let hits = n_uniq.saturating_sub(miss_ids.len());
        if hits > 0 {
            self.stats.hits += hits as u64;
            if layer_idx < 40 {
                self.stats.layer_hits[layer_idx] += hits as u64;
            }
        }
        for &e in miss_ids {
            self.stats.misses += 1;
            if layer_idx < 40 {
                self.stats.layer_misses[layer_idx] += 1;
            }
            let mut log = self.miss_ids.borrow_mut();
            if log.len() < 512 {
                log.push((layer_idx as u8, e));
            }
        }
        if !miss_ids.is_empty() && self.filled >= self.n_slots && self.victim_kernel.is_none() {
            // Victim selection reads the host freq mirror + last_used mirror; refresh both.
            // XT72 v4: with the device victim kernel the scoring state stays
            // on-device; alloc_misses falls back to this refresh only if the
            // device victim list runs short.
            self.download_freq(gpu, tick)?;
            self.download_last_used(gpu)?;
        }
        self.alloc_misses(gpu, layer_idx, miss_ids, tick_start, tick, Instant::now())
    }

    /// XT31 (`MOE_PRELOAD=1`): fold one prefill chunk's harvested routing ids into the profile.
    /// `n_real` = real tokens in the chunk (padding rows are not copied), `n_rows` = accumulator
    /// rows written this chunk (the PF_LAYERS-filtered spilled count). Called after the chunk's
    /// compute wait, so the GPU is done writing the accumulator (Bar/Host heaps are coherent).
    pub(crate) fn harvest_fold(&mut self, n_real: u32, n_rows: usize) {
        if self.ids_acc.is_none() {
            return;
        }
        let base = unsafe { self.ids_acc.as_mut().unwrap().bytes_mut().as_ptr() as *const u32 };
        let row_u32 = (self.ids_acc_stride / 4) as usize;
        for i in 0..n_rows.min(self.profile.len()) {
            let row =
                unsafe { std::slice::from_raw_parts(base.add(i * row_u32), n_real as usize * 8) };
            for &id in row {
                let e = id as usize;
                if e < N_EXP {
                    self.profile[i][e] = self.profile[i][e].saturating_add(1);
                }
            }
        }
    }

    /// XT31 (`MOE_PRELOAD=1`): bulk-DMA the top-K profiled experts of each non-resident spilled
    /// layer into free slots, so decode starts warm instead of paying `ensure()` misses spread over
    /// the first rounds. One reusable DMA command; experts that already hold a slot (ring-keep
    /// registrations under `PF_LAYERS`, tail quiet steps) are skipped. Freq is seeded from the
    /// profile count (saturating), so LRU treats them as proven-hot and ages them via the usual
    /// 4096-ensure halving. The profile persists across requests by design (session prior).
    pub(crate) fn preload(&mut self, gpu: &Gpu) -> Result<()> {
        if !preload_on() || self.ids_acc.is_none() {
            return Ok(());
        }
        let (_, n_ring) = self.prefill_ring_info();
        let resident = if ring_keep() && self.kv_planes_bytes == 0 {
            n_ring.min(self.spilled.len())
        } else {
            0
        };
        let n_targets = self.spilled.len().saturating_sub(resident);
        if n_targets == 0 {
            return Ok(());
        }
        let k_req = preload_topk();
        let free = self.n_slots.saturating_sub(self.filled);
        let k = (free / n_targets).min(k_req);
        if k == 0 {
            return Ok(());
        }
        // Fully resolved copy jobs: (src buf, src off, dst buf, dst off, size).
        let mut jobs: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)> = Vec::new();
        let mut dma_bytes = 0u64;
        let mut n_assigned = 0usize;
        let mut targets_done: Vec<usize> = Vec::new();
        let tick_start = self.tick;
        for ti in 0..n_targets {
            let il = self.spilled[ti];
            let mut order: Vec<(usize, u32)> = self.profile[ti]
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, c)| c > 0)
                .collect();
            order.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            order.truncate(k);
            if order.is_empty() {
                continue;
            }
            let (hb, ho, st) = {
                let cl = self.layers[il].as_ref().unwrap();
                (cl.host_buf, cl.host_off, cl.stride)
            };
            for &(e, cnt) in &order {
                if self.slot_of[il][e] != NONE {
                    continue; // already resident (ring-keep or a tail step)
                }
                self.tick += 1;
                let t = self.tick;
                let slot = if self.filled < self.n_slots {
                    let s = self.filled as u16;
                    self.filled += 1;
                    s
                } else {
                    self.pick_victim(tick_start)
                };
                let (old_l, old_e) = self.owner[slot as usize];
                if old_l != NONE {
                    self.slot_of[old_l as usize][old_e as usize] = NONE;
                    self.map_set(old_l as usize, old_e as usize, 0);
                    let old_cl = self.layers[old_l as usize].as_mut().unwrap();
                    let oe = old_e as u64;
                    Self::write_expert_ptrs(
                        old_cl,
                        old_e as usize,
                        [
                            old_cl.host_addr[0] + oe * old_cl.stride[0],
                            old_cl.host_addr[1] + oe * old_cl.stride[1],
                            old_cl.host_addr[2] + oe * old_cl.stride[2],
                        ],
                    );
                }
                self.owner[slot as usize] = (il as u16, e as u16);
                self.owner_dirty = true;
                self.slot_of[il][e] = slot;
                self.map_set(il, e, slot as u32 + 1);
                self.last_used[slot as usize] = t;
                let (dbuf, doff, dst_base) = self.slot_dst(slot as u64);
                {
                    let cl = self.layers[il].as_mut().unwrap();
                    Self::write_expert_ptrs(
                        cl,
                        e,
                        [dst_base, dst_base + self.up_off, dst_base + self.down_off],
                    );
                }
                self.freq[il][e] = self.freq[il][e].max(cnt.min(u16::MAX as u32) as u16);
                self.freq_seed(il, e, self.freq[il][e] as u32);
                let offs = [0u64, self.up_off, self.down_off];
                for m in 0..3 {
                    jobs.push((hb[m], ho[m] + e as u64 * st[m], dbuf, doff + offs[m], st[m]));
                }
                dma_bytes += st[0] + st[1] + st[2];
                n_assigned += 1;
            }
            targets_done.push(il);
        }
        if jobs.is_empty() {
            return Ok(());
        }
        let t_dma = Instant::now();
        self.stats.miss_runs += 1;
        self.stats.dma_bytes += dma_bytes;
        gpu.run_reusable(&self.copy_cmd, |r| {
            r.cat = gpu::DmaCat::Moe; // XT39 ledger
            for &(sb, so, db, doff, sz) in &jobs {
                r.copy_raw(sb, so, db, doff, sz);
            }
            r.barrier();
        })?;
        self.stats.dma_s += t_dma.elapsed().as_secs_f64();
        if !self.preload_logged {
            self.preload_logged = true;
            let mut parts = String::new();
            for &il in &targets_done {
                let ti = match self.spilled.iter().position(|&x| x == il) {
                    Some(t) => t,
                    None => continue,
                };
                let prof = &self.profile[ti];
                let total: u64 = prof.iter().map(|&c| c as u64).sum();
                let nz = prof.iter().filter(|&&c| c > 0).count();
                let mut idx: Vec<(u32, usize)> = prof
                    .iter()
                    .copied()
                    .enumerate()
                    .map(|(i, c)| (c, i))
                    .collect();
                idx.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                let top: Vec<String> = idx
                    .iter()
                    .take(64)
                    .map(|&(c, i)| format!("{}x{}", i, c))
                    .collect();
                parts.push_str(&format!(
                    " | L{} tot={} nz={} top[{}]",
                    il,
                    total,
                    nz,
                    top.join(",")
                ));
            }
            eprintln!(
                "MOE_PRELOAD: {} slots across layers {:?} (top-K={}, {:.1} MiB, seeded from the prefill routing profile){}",
                n_assigned,
                targets_done,
                k,
                dma_bytes as f64 / (1024.0 * 1024.0),
                parts
            );
        }
        Ok(())
    }

    /// (buffer handle, offset within it, device address) of a slot's first byte. XT29: slots at or
    /// past `ext_n_pool` live in the borrowed scratch extension instead of `pool`. Resolves via
    /// [`slot_dst_resolve`] against this cache's [`SlotSpace`]; the pool and window-A device
    /// addresses equal the canonical [`slot_addr`] primitive.
    pub(crate) fn slot_dst(&self, slot: u64) -> (vk::Buffer, u64, u64) {
        slot_dst_resolve(
            &SlotSpace {
                pool_buf: self.pool.buf,
                pool_addr: self.pool.addr,
                ext_buf: self.ext_buf,
                ext_n_pool: self.ext_n_pool,
                slot_bytes: self.slot_bytes,
                a_base: self.ext_base,
                a_n: self.ext_a_n,
                b_off: self.ext_b_off,
                b_base: self.ext_b_base,
                b_n: self.ext_b_n,
                c_off: self.ext_c_off,
                c_base: self.ext_c_base,
            },
            slot,
        )
    }

    /// Extends the slot space into a foreign buffer (e.g. prefill scratch) — the canonical
    /// single-region form of the v2 storage-backend abstraction. Slots `[0, ext_n_pool)` stay in
    /// the dedicated pool; the new slots `[ext_n_pool, n_slots)` live in `buf` starting at the
    /// window at buffer-relative offset `base_off`. Miss DMA resolves destinations through
    /// `ext_off` (buffer-relative, as [`Recorder::copy_raw`] requires); directory writes use
    /// `ext_base = buf.addr + base_off` (device address). One-shot: later calls are no-ops, and
    /// `destroy` does not free the foreign buffer — the caller keeps ownership. `n_extra` is
    /// saturated so slot ids stay below [`NONE`]; when no room remains nothing attaches.
    /// Capacity/eligibility checks (does the scratch tail have room? is headroom >=
    /// `MIN_POOL_SLOTS` x slot_bytes?) are the caller's job — this module carries no ctx/card
    /// gates. It does not grow the XT72 device-check mirrors (`dev_last_used` / `dev_owner`); a
    /// caller running under [`device_check`] must use [`Self::attach_windows`] or extend those
    /// mirrors itself. Attach runs at load time, where `n_slots == n_slots_max`.
    pub fn attach(&mut self, buf: &Buffer, base_off: u64, n_extra: usize) {
        if self.ext_buf.is_some() {
            return;
        }
        // Saturation (PR shape): slot ids are u16 and NONE means "absent", so the extended space
        // must stay below NONE.
        let extra = ext_attach_extra(self.n_slots, n_extra);
        if extra == 0 {
            return;
        }
        self.ext_n_pool = self.n_slots;
        self.owner.resize(self.n_slots + extra, (NONE, NONE));
        self.last_used.resize(self.n_slots + extra, 0);
        self.ext_a_n = extra;
        self.ext_buf = Some(buf.buf);
        self.ext_base = buf.addr + base_off;
        self.ext_off = base_off;
        self.n_slots_max += extra;
        self.n_slots += extra;
    }

    fn ext_c_on() -> bool {
        !std::env::var("MOE_EXT_C").is_ok_and(|x| x == "0")
    }

    /// XT29 (`MOE_SCRATCH_POOL=1`): windowed form of [`MoeCache::attach`] — extend the slot space
    /// over two ranges of a foreign buffer (the prefill scratch) — A `[off_a, off_a+bytes_a)` (the
    /// leading xn/partials window) and B `[off_b, off_b+bytes_b)` (the dead fam head between
    /// residual and the planes tail). Window A's offset must be slot-aligned (the caller passes 0);
    /// window B's start is rounded UP to the next slot multiple and its byte count shrinks by the
    /// slack (XT33), so neither range can start inside a preceding region's tail. The host copies
    /// stay authoritative, so [`Self::invalidate_ext`] can drop every extension slot wholesale
    /// before the buffer is clobbered. No-op when already attached or when the two ranges fit
    /// fewer than 32 slots. If the build-time feasibility check failed (planes stayed in the pool
    /// tail), `set_kv_active` still shrinks to `n_slots_deep`, which excludes the extension — safe,
    /// just silently lossy.
    /// XT37 (default ON since 2026-12-11; opt out with `MOE_EXT_C=0`): activate window C — the
    /// residual region as extension slots. Route (a) fill-order safety; hardening route (b)
    /// (explicit handoff copy) in 7900xt_todo.md XT37 (documented hardening path; adoption verified
    /// empirically).
    pub(crate) fn attach_windows(
        &mut self,
        gpu: &Gpu,
        buf: &Buffer,
        off_a: u64,
        bytes_a: u64,
        off_b: u64,
        bytes_b: u64,
    ) {
        if self.ext_buf.is_some() {
            return;
        }
        // XT33: window B's start rounds UP to the next slot multiple. Flooring placed B slot 0 up to
        // one slot inside the residual region's capacity tail (latent overlap — masked because prompts
        // rarely end at a chunk multiple and B slots are only reached after A fills). Rounding up costs
        // <1 slot; `bytes_b` shrinks by the slack so the top end stays ≤ planes_start. Window A: the
        // sole caller passes off_a = 0 and `slot_dst`'s A branch ignores off_a, so no rounding applies
        // there — the assert documents that invariant.
        debug_assert_eq!(
            off_a % self.slot_bytes,
            0,
            "window A offset must be slot-aligned"
        );
        let off_b_up = off_b.next_multiple_of(self.slot_bytes);
        let bytes_b = bytes_b.saturating_sub(off_b_up - off_b);
        let off_b = off_b_up;
        let na = (bytes_a / self.slot_bytes) as usize;
        let nb = (bytes_b / self.slot_bytes) as usize;
        // XT37 (default ON): window C = the residual region itself, `[off_a+bytes_a, off_b)`
        // — the gap between A and B. Dead during decode after the round-1 `HSrc::Chunk`
        // handoff, while C indices are only reached after pool+A+B fill (sequential allocator):
        // route (a) fill-order safety. `invalidate_ext` covers C for free.
        let off_c = off_a + bytes_a;
        let nc = if Self::ext_c_on() {
            (off_b.saturating_sub(off_c) / self.slot_bytes) as usize
        } else {
            0
        };
        if na + nb + nc < 32 {
            return;
        }
        let extra = na + nb + nc;
        self.owner.resize(self.n_slots_max + extra, (NONE, NONE));
        self.last_used.resize(self.n_slots_max + extra, 0);
        self.ext_buf = Some(buf.buf);
        self.ext_base = buf.addr + (off_a / self.slot_bytes) * self.slot_bytes;
        self.ext_a_n = na;
        self.ext_b_off = off_b;
        self.ext_b_base = buf.addr + off_b;
        self.ext_b_n = nb;
        self.ext_c_off = off_c;
        self.ext_c_base = buf.addr + off_c;
        self.ext_c_n = nc;
        self.ext_n_pool = self.n_slots_max;
        self.n_slots_max += extra;
        self.n_slots = self.n_slots_max;
        // XT72 v3: grow the device last_used buffer to cover extension slots. `attach`
        // runs at load time (prefill), before any check kernel can stamp a slot.
        if self.dev_last_used.is_some() {
            let n = (self.n_slots_max as u64) * 4;
            if let Some(b) = self.dev_last_used.take() {
                gpu.free(b);
            }
            if let Some(b) = self.stage_last_used.take() {
                gpu.free(b);
            }
            self.dev_last_used = Some(gpu.buffer(Heap::Device, n).expect("dev last_used buffer"));
            self.stage_last_used = Some(gpu.buffer(Heap::Host, n).expect("last_used staging"));
            // Same zero-init requirement as the initial allocation (see `new`).
            let dev = self.dev_last_used.as_ref().unwrap();
            gpu.once(|r| r.fill(dev, 0, n, 0))
                .expect("zero dev last_used");
        }
        // XT72 v4: grow the owner mirror with the extension slots; the enlarged
        // host vec (resized above) re-uploads wholesale at the next sync.
        if self.dev_owner.is_some() {
            let n = (self.n_slots_max as u64) * 4;
            if let Some(b) = self.dev_owner.take() {
                gpu.free(b);
            }
            if let Some(b) = self.stage_owner.take() {
                gpu.free(b);
            }
            self.dev_owner = Some(gpu.buffer(Heap::Device, n).expect("dev owner buffer"));
            self.stage_owner = Some(gpu.buffer(Heap::Host, n).expect("owner staging"));
            self.owner_dirty = true;
        }
        eprintln!(
            "MOE_SCRATCH_POOL: +{} extension slots (A {} slots/{:.1} MiB @ 0x{:x}; B {} slots/{:.1} MiB @ 0x{:x}); {} slots total, ring {}",
            extra,
            na,
            (na as u64 * self.slot_bytes) as f64 / (1024.0 * 1024.0),
            self.ext_base,
            nb,
            (nb as u64 * self.slot_bytes) as f64 / (1024.0 * 1024.0),
            self.ext_b_base,
            self.n_slots_max,
            self.prefill_ring_info().1
        );
        if nc > 0 {
            eprintln!(
                "MOE_EXT_C: +{} slots ({:.1} MiB @ 0x{:x}) — residual region as window C (fill-order gated: reached only after pool+A+B; invalidated at prefill entry)",
                nc,
                (nc as u64 * self.slot_bytes) as f64 / (1024.0 * 1024.0),
                self.ext_c_base
            );
        }
    }

    pub(crate) fn ext_attached(&self) -> bool {
        self.ext_buf.is_some()
    }

    /// XT29: drop every cached expert that lives in the scratch extension — the buffer is about to
    /// be clobbered by prefill compute or the vision tower. Host copies stay authoritative, so the
    /// experts are simply re-DMA'd on their next miss; `filled` rewinds to the pool boundary so the
    /// extension refills before any main-pool victim is picked. Canonical v2 name (was
    /// `invalidate_extra`); the ownership clear itself lives in [`clear_ext_ownership`], the
    /// directory repoint-to-host and device-mirror updates stay here.
    pub(crate) fn invalidate_ext(&mut self) {
        crate::moe_dynamic_pin::note_band_invalidation();
        if self.ext_buf.is_none() {
            return;
        }
        let cleared = clear_ext_ownership(
            &mut self.owner,
            &mut self.last_used,
            &mut self.slot_of,
            &mut self.filled,
            self.ext_n_pool,
            self.n_slots_max,
        );
        for (l, e) in cleared {
            self.map_set(l, e, 0);
            let old_cl = self.layers[l].as_mut().unwrap();
            let oe = e as u64;
            Self::write_expert_ptrs(
                old_cl,
                e,
                [
                    old_cl.host_addr[0] + oe * old_cl.stride[0],
                    old_cl.host_addr[1] + oe * old_cl.stride[1],
                    old_cl.host_addr[2] + oe * old_cl.stride[2],
                ],
            );
            self.owner_dirty = true;
        }
    }

    /// Removes and returns the missed `(layer, expert)` IDs accumulated since the last call
    /// (XT8 locality probe; capped between snapshots).
    pub fn take_miss_ids(&self) -> Vec<(u8, u16)> {
        std::mem::take(&mut *self.miss_ids.borrow_mut())
    }

    pub(crate) fn pool_buf(&self) -> &Buffer {
        &self.pool
    }

    /// First slot index living in the scratch extension (main-pool boundary);
    /// permanent pins must stay below it (`invalidate_ext` never touches them).
    pub(crate) fn ext_pool_boundary(&self) -> u16 {
        self.ext_n_pool.min(u16::MAX as usize) as u16
    }

    pub(crate) fn pool_size(&self) -> u64 {
        self.pool.size
    }

    /// Returns `(layer_bytes, n_ring)` for borrowing `self.pool` as a 1- or 2-slot prefill ring.
    pub(crate) fn prefill_ring_info(&self) -> (u64, usize) {
        let Some(&first) = self.spilled.first() else {
            return (0, 0);
        };
        let cl = self.layers[first].as_ref().unwrap();
        // XT30: the slot-layout ring spans exactly 256 pool slots per layer; that is at most one
        // 256 B pad larger than the matrix-major `layer_bytes` (256*x is always 256-aligned).
        let layer_bytes = if ring_keep() {
            N_EXPERT * self.slot_bytes
        } else {
            (N_EXPERT * cl.stride[0]).next_multiple_of(256)
                + (N_EXPERT * cl.stride[1]).next_multiple_of(256)
                + (N_EXPERT * cl.stride[2]).next_multiple_of(256)
        };
        let usable = if self.kv_active {
            self.pool.size.saturating_sub(self.kv_planes_bytes)
        } else {
            self.pool.size
        };
        let mut n_ring = ring_depth(usable, layer_bytes, prefill_ring_forced());
        // XT28 experiment: the prefill scratch is aliased out of this pool past the ring zone, so
        // the ring can never use more than one slot (two would overlap the scratch region).
        if unify_arena() {
            n_ring = n_ring.min(1);
        }
        log_ring_once(n_ring, usable, layer_bytes, self.kv_planes_bytes);
        (layer_bytes, n_ring)
    }

    pub(crate) fn ring_moe_w(&self, layer_idx: usize, slot: usize, orig: &MoeW) -> MoeW {
        let mut w = *orig;
        if ring_keep() {
            // XT30: slot-layout ring — expert e of ring slot `slot` lives at pool slot
            // slot*256+e (gate@+0, up@+up_off, down@+down_off), so the decode slot stride
            // addresses all three matrices.
            let base = self.pool.addr + (slot as u64) * N_EXPERT * self.slot_bytes;
            w.gate.addr = base;
            w.gate.stride = self.slot_bytes;
            w.up.addr = base + self.up_off;
            w.up.stride = self.slot_bytes;
            w.down.addr = base + self.down_off;
            w.down.stride = self.slot_bytes;
            return w;
        }
        let (layer_bytes, _) = self.prefill_ring_info();
        let cl = self.layers[layer_idx].as_ref().unwrap();
        let base = self.pool.addr + (slot as u64) * layer_bytes;
        let g_sz = (N_EXPERT * cl.stride[0]).next_multiple_of(256);
        let u_sz = (N_EXPERT * cl.stride[1]).next_multiple_of(256);
        w.gate.addr = base;
        w.gate.stride = cl.stride[0];
        w.up.addr = base + g_sz;
        w.up.stride = cl.stride[1];
        w.down.addr = base + g_sz + u_sz;
        w.down.stride = cl.stride[2];
        w
    }

    pub(crate) fn record_ring_copy(&self, r: &mut Recorder<'_>, layer_idx: usize, slot: usize) {
        let cl = self.layers[layer_idx].as_ref().unwrap();
        if ring_keep() {
            // XT30: copy in decode slot layout — expert e of ring slot `slot` lands at pool slot
            // slot*256+e. 768 small copies per layer instead of 3 bulk ones; same bytes, same
            // dma/comp semaphore overlap.
            let dst0 = (slot as u64) * N_EXPERT * self.slot_bytes;
            let offs = [0u64, self.up_off, self.down_off];
            for e in 0..N_EXP {
                for k in 0..3 {
                    r.copy_raw(
                        cl.host_buf[k],
                        cl.host_off[k] + (e as u64) * cl.stride[k],
                        self.pool.buf,
                        dst0 + (e as u64) * self.slot_bytes + offs[k],
                        cl.stride[k],
                    );
                }
            }
            r.barrier();
            return;
        }
        let (layer_bytes, _) = self.prefill_ring_info();
        let dst_base = (slot as u64) * layer_bytes;
        let g_sz = (N_EXPERT * cl.stride[0]).next_multiple_of(256);
        let u_sz = (N_EXPERT * cl.stride[1]).next_multiple_of(256);
        let dst_offs = [0u64, g_sz, g_sz + u_sz];
        for k in 0..3 {
            r.copy_raw(
                cl.host_buf[k],
                cl.host_off[k],
                self.pool.buf,
                dst_base + dst_offs[k],
                N_EXPERT * cl.stride[k],
            );
        }
        r.barrier();
    }

    pub(crate) fn reset_after_prefill(&mut self) {
        crate::moe_dynamic_pin::note_band_invalidation();
        // XT30 (`MOE_RING_KEEP=1`, requires `MOE_SCRATCH_POOL=1`): the ring copies are already in
        // decode slot layout, so the last `n_ring` spilled layers can stay registered as resident
        // cache slots instead of being discarded. Registration needs the pool tail free of KV
        // planes (feasible SP geometry); the infeasible edge falls back to the wipe.
        let (_, n_ring) = self.prefill_ring_info();
        // XT30 review: mirror run_prefill_ring's PF_LAYERS truncation — only layers below the debug
        // cap were ring-copied, so only those may be registered; an empty kept list means the ring
        // path fell back to record_prefill and nothing is resident.
        let n_layers = std::env::var("PF_LAYERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(N_LAYER);
        let kept: Vec<usize> = self
            .spilled
            .iter()
            .copied()
            .filter(|&il| il < n_layers)
            .collect();
        if ring_keep() && self.kv_planes_bytes == 0 && n_ring >= 1 && !kept.is_empty() {
            // XT82 (`MOE_PIN_PERMANENT=1`): capture the permanent pins' ownership
            // before the wipe; restored below so their registrations (and bytes)
            // survive prefill — `register` then skips them as already placed.
            // Eviction during decode is unchanged: a clobbered pin slot simply
            // snapshots as absent at the next `reset_and_register` and re-DMAs.
            let perm_saved: Vec<(u16, u16, u16)> = (self.perm_range.0..self.perm_range.1)
                .filter_map(|s| {
                    let (l, e) = self.owner[s as usize];
                    (l != NONE).then_some((s, l, e))
                })
                .collect();
            self.filled = 0;
            self.owner.fill((NONE, NONE));
            self.owner_dirty = true; // XT72 v4 audit: wipe must refresh the device owner mirror
            for idx in 0..self.spilled.len() {
                let il = self.spilled[idx];
                self.slot_of[il].fill(NONE);
                self.map_clear_layer(il);
                let cl = self.layers[il].as_mut().unwrap();
                Self::init_ptrs(cl);
            }
            let keep_from = kept.len().saturating_sub(n_ring);
            let n_reg = kept.len() - keep_from;
            debug_assert!(n_reg * N_EXP <= self.n_slots_max);
            for (k, &il) in kept[keep_from..].iter().enumerate() {
                let r = (keep_from + k) % n_ring;
                let cl = self.layers[il].as_mut().unwrap();
                for e in 0..N_EXP {
                    let slot = (r * N_EXP + e) as u16;
                    self.owner[slot as usize] = (il as u16, e as u16);
                    self.owner_dirty = true;
                    self.slot_of[il][e] = slot;
                    // v2: device map syncs from slot_of at the next decode sync point;
                    // just mark dirty here (`cl` borrows self.layers across this loop).
                    self.map_dirty = true;
                    self.last_used[slot as usize] = self.tick;
                    // Seeded hot so bump-allocator victims (freq 0) lose to them first, but still
                    // evictable once real decode traffic out-freqs the seed.
                    self.freq[il][e] = RING_KEEP_FREQ;
                    self.freq_dirty = true;
                    self.seed_list.push((il, e as u16, RING_KEEP_FREQ as u32));
                    let dst = self.pool.addr + (slot as u64) * self.slot_bytes;
                    Self::write_expert_ptrs(cl, e, [dst, dst + self.up_off, dst + self.down_off]);
                }
            }
            // Registered ring slots are contiguous [0, n_reg*256); the bump allocator resumes past them.
            // XT57: stamp the registration tick — slots never used since sort first as victims.
            self.ring_reg_tick = self.tick;
            self.filled = n_reg * N_EXP;
            // XT82: restore permanent-pin registrations captured above the wipe.
            for &(slot, il, e) in &perm_saved {
                self.owner[slot as usize] = (il, e);
                self.owner_dirty = true;
                self.slot_of[il as usize][e as usize] = slot;
                self.map_dirty = true;
                let (_, _, dst_base) = self.slot_dst(slot as u64);
                let cl = self.layers[il as usize].as_mut().unwrap();
                Self::write_expert_ptrs(
                    cl,
                    e as usize,
                    [dst_base, dst_base + self.up_off, dst_base + self.down_off],
                );
                self.filled = self.filled.max(slot as usize + 1);
            }
            if !self.ring_keep_logged {
                self.ring_keep_logged = true;
                eprintln!(
                    "MOE_RING_KEEP: {} resident slots registered (layers {:?}, ring {}, freq seed {})",
                    n_reg * N_EXP,
                    &kept[keep_from..],
                    n_ring,
                    RING_KEEP_FREQ
                );
            }
            return;
        }
        self.filled = 0;
        self.perm_range = (0, 0); // full-wipe geometry: no permanent range survives
        self.ring_reg_tick = u64::MAX;
        self.owner.fill((NONE, NONE));
        self.owner_dirty = true; // XT72 v4 audit: wipe must refresh the device owner mirror
        for idx in 0..self.spilled.len() {
            let il = self.spilled[idx];
            self.slot_of[il].fill(NONE);
            self.map_clear_layer(il);
            let cl = self.layers[il].as_mut().unwrap();
            Self::init_ptrs(cl);
        }
    }

    pub fn destroy(self, gpu: &Gpu) {
        gpu.destroy_reusable(self.copy_cmd);
        gpu.free(self.pool);
        gpu.free(self.ids_bar);
        for b in [
            self.dev_map,
            self.dev_freq,
            self.dev_last,
            self.dev_miss,
            self.stage_map,
            self.stage_freq,
            self.stage_last,
            self.stage_miss,
            self.dev_last_used,
            self.stage_last_used,
            self.dev_owner,
            self.stage_owner,
            self.dev_victim,
            self.stage_victim,
        ]
        .into_iter()
        .flatten()
        {
            gpu.free(b);
        }
        if let Some(b) = self.ids_acc {
            gpu.free(b);
        }
        for cl in self.layers.into_iter().flatten() {
            gpu.free(cl.ptrs_bar);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_depth_capacity_ladder() {
        // Two slots need two full layers usable; one slot needs one.
        assert_eq!(ring_depth(512, 256, None), 2);
        assert_eq!(ring_depth(511, 256, None), 1);
        assert_eq!(ring_depth(256, 256, None), 1);
        assert_eq!(ring_depth(255, 256, None), 0);
        assert_eq!(ring_depth(0, 256, None), 0);
    }

    #[test]
    fn ring_depth_forced_clamps_to_capacity() {
        // A forced depth deeper than capacity clamps down; shallower is honored; 0 disables.
        assert_eq!(ring_depth(512, 256, Some(1)), 1);
        assert_eq!(ring_depth(512, 256, Some(2)), 2);
        assert_eq!(ring_depth(300, 256, Some(2)), 1);
        assert_eq!(ring_depth(100, 256, Some(2)), 0);
        assert_eq!(ring_depth(512, 256, Some(0)), 0);
    }

    #[test]
    fn ring_depth_env_parse() {
        assert_eq!(parse_ring_depth(Some("0")), Some(0));
        assert_eq!(parse_ring_depth(Some("1")), Some(1));
        assert_eq!(parse_ring_depth(Some("2")), Some(2));
        assert_eq!(parse_ring_depth(Some("auto")), None);
        assert_eq!(parse_ring_depth(Some("3")), None);
        assert_eq!(parse_ring_depth(None), None);
    }

    #[test]
    fn slot_addr_resolves_pool_and_ext_regions() {
        // ext_n_pool = 4: slots 0..3 in the pool, 4+ in the ext region.
        let pool_addr = 0x1000u64;
        let ext_base = 0x9000u64;
        let sb = 256u64;
        assert_eq!(slot_addr(pool_addr, ext_base, 4, 3, sb), pool_addr + 3 * sb);
        assert_eq!(slot_addr(pool_addr, ext_base, 4, 4, sb), ext_base);
        assert_eq!(slot_addr(pool_addr, ext_base, 4, 5, sb), ext_base + sb);
    }

    #[test]
    fn slot_addr_without_attach_resolves_everything_to_pool() {
        // Default geometry: ext_n_pool == n_slots, so every slot id takes the pool branch.
        let pool_addr = 0x2000u64;
        let n_slots = 96usize;
        for slot in 0..n_slots as u16 {
            assert_eq!(
                slot_addr(pool_addr, 0, n_slots, slot, 512),
                pool_addr + slot as u64 * 512
            );
        }
    }

    #[test]
    fn slot_dst_pool_only_resolves_everything_to_pool() {
        // Golden pin (default, no attach): every slot resolves to the pool — the same
        // (buf, off, addr) triple the pre-v2 inline branching produced.
        const POOL_BUF: u64 = 0xA1;
        const POOL_ADDR: u64 = 0x1_0000;
        const SB: u64 = 512;
        let n_slots = 6usize;
        let space = SlotSpace {
            pool_buf: POOL_BUF,
            pool_addr: POOL_ADDR,
            ext_buf: None,
            ext_n_pool: n_slots,
            slot_bytes: SB,
            a_base: 0,
            a_n: 0,
            b_off: 0,
            b_base: 0,
            b_n: 0,
            c_off: 0,
            c_base: 0,
        };
        for slot in 0..n_slots as u64 {
            assert_eq!(
                slot_dst_resolve(&space, slot),
                (POOL_BUF, slot * SB, POOL_ADDR + slot * SB)
            );
        }
    }

    #[test]
    fn slot_dst_windows_a_b_c_golden_triples() {
        // Golden pins derived from the pre-v2 inline arithmetic: 10 pool slots at 0x1_0000;
        // window A = 4 slots at ext base 0x9_0000 (off_a = 0, so its region-relative offset
        // equals a buffer-absolute one); window B = 2 slots at buffer offset 2560; window C =
        // 1 slot at buffer offset 2048.
        const POOL_BUF: u64 = 0xA1;
        const EXT_BUF: u64 = 0xB2;
        const POOL_ADDR: u64 = 0x1_0000;
        const EXT_BASE: u64 = 0x9_0000;
        const SB: u64 = 512;
        let space = SlotSpace {
            pool_buf: POOL_BUF,
            pool_addr: POOL_ADDR,
            ext_buf: Some(EXT_BUF),
            ext_n_pool: 10,
            slot_bytes: SB,
            a_base: EXT_BASE,
            a_n: 4,
            b_off: 2560,
            b_base: EXT_BASE + 2560,
            b_n: 2,
            c_off: 2048,
            c_base: EXT_BASE + 2048,
        };
        // Pool: slot 9 (the last pool slot).
        assert_eq!(
            slot_dst_resolve(&space, 9),
            (POOL_BUF, 9 * SB, POOL_ADDR + 9 * SB)
        );
        // Window A: k = slot - ext_n_pool; off is region-relative, addr = a_base + k * sb.
        assert_eq!(slot_dst_resolve(&space, 10), (EXT_BUF, 0, EXT_BASE));
        assert_eq!(
            slot_dst_resolve(&space, 13),
            (EXT_BUF, 3 * SB, EXT_BASE + 3 * SB)
        );
        // Window B: k2 = k - a_n; off = b_off + k2 * sb.
        assert_eq!(
            slot_dst_resolve(&space, 14),
            (EXT_BUF, 2560, EXT_BASE + 2560)
        );
        assert_eq!(
            slot_dst_resolve(&space, 15),
            (EXT_BUF, 2560 + SB, EXT_BASE + 2560 + SB)
        );
        // Window C: k3 = k - (a_n + b_n); off = c_off + k3 * sb.
        assert_eq!(
            slot_dst_resolve(&space, 16),
            (EXT_BUF, 2048, EXT_BASE + 2048)
        );
        // Agreement: pool and window-A device addresses equal the canonical slot_addr.
        for slot in [9u64, 10, 11, 12, 13] {
            assert_eq!(
                slot_dst_resolve(&space, slot).2,
                slot_addr(POOL_ADDR, EXT_BASE, 10, slot as u16, SB)
            );
        }
    }

    #[test]
    fn ext_attach_extra_saturates_below_none() {
        assert_eq!(ext_attach_extra(8, 5), 5);
        // Slot ids must stay below NONE (u16::MAX): only room for 2 more.
        assert_eq!(ext_attach_extra(NONE as usize - 2, 10), 2);
        assert_eq!(ext_attach_extra(NONE as usize, 1), 0);
        // Beyond the space: saturating_sub guards against underflow.
        assert_eq!(ext_attach_extra(NONE as usize + 1, 4), 0);
    }

    #[test]
    fn clear_ext_ownership_clears_only_ext_band() {
        // Golden pin for MoeCache::invalidate_ext's pure core: pool-band ownership survives,
        // ext-band ownership clears, filled rewinds to the pool boundary.
        let mut slot_of = vec![[NONE; N_EXP]; 8];
        slot_of[3][7] = 2; // pool slot (owner below) — must survive
        slot_of[5][9] = 10; // ext slot (owner below) — cleared via its owner entry
        let mut owner = vec![(NONE, NONE); 12];
        owner[2] = (3, 7); // pool band — survives
        owner[6] = (5, 9); // ext band (ext_n_pool = 4) — cleared
        let mut last_used = vec![0u64; 12];
        last_used[6] = 42;
        let mut filled = 12usize;
        let cleared =
            clear_ext_ownership(&mut owner, &mut last_used, &mut slot_of, &mut filled, 4, 12);
        assert_eq!(cleared, vec![(5, 9)]);
        assert_eq!(slot_of[3][7], 2);
        assert_eq!(slot_of[5][9], NONE);
        assert_eq!(owner[2], (3, 7));
        assert_eq!(owner[6], (NONE, NONE));
        assert_eq!(last_used[6], 0);
        assert_eq!(filled, 4); // rewound to the pool boundary
    }
}
