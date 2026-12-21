//! Slot cache of a tiered K/V cache (TODO T3): blocks kept on the card by use, not by age.
//!
//! The ring holds the most recent cells; a selected block that left it is read from host memory at the
//! link's rate. Selections are sticky, so each cache gets `slots` blocks of card memory besides the
//! ring: `attn_promote` (before `attn_sparse`, in the same command buffer) copies every selected cold
//! block that has no slot into one, first in first out, and `attn_sparse` reads a cold cell from its
//! block's slot when the map names one. A slot holds the block's bytes, so nothing changes in what is
//! computed. Layout of the block at [`AttnCache::slot`]:
//!
//! ```text
//! hand   u32 (+ 12 B)        slots given out so far
//! map    u32[ctx / 4]        block → slot, NONE, or CLAIM inside `attn_promote`
//! owner  u32[slots]          slot → block, or NONE
//! K, V   [slots][4][2] cells slot planes, a block as in the host planes
//! ```
//!
//! The map is only right for the sequence it was filled on: `Decoder::tier_before` empties it when
//! the sequence is cut back into the cells that may have slots, or replaced.

use super::*;

/// Fewest slots a cache may have: one `attn_promote` dispatch gives out up to 4 columns × 512 blocks
/// and must not give a slot twice.
pub const SLOTS_MIN: u32 = 4 * TOP_BLOCKS;

/// Slots per cache for a context of `ctx` cells whose planes on the card hold `hot` cells (`hot` = 0:
/// the default ring is meant): `KV_SLOTS=n` (a power of two ≥ [`SLOTS_MIN`], or 0 for none), else 4,096
/// above 65536 (8 × the selection: T0's traces miss ≈ 10 % of the cold blocks there, first in first
/// out as well as least recently used) and none for an untiered cache.
pub fn kv_slots(ctx: u32, hot: u32) -> u32 {
    let n = match std::env::var("KV_SLOTS") {
        Ok(v) => v.parse().expect("KV_SLOTS: blocks"),
        Err(_) if ctx > 65536 => 4096,
        Err(_) => 0,
    };
    if n == 0 || (hot != 0 && hot >= ctx) {
        return 0;
    }
    assert!(
        n >= SLOTS_MIN && n.is_power_of_two(),
        "KV_SLOTS = {n}: a power of two, at least {SLOTS_MIN}"
    );
    n
}

/// Push block of `kernels/attn_promote.comp`.
#[repr(C)]
#[derive(Clone, Copy)]
struct PromoteArgs {
    step: u64,
    sel: u64,
    nsel: u64,
    map: u64,
    owner: u64,
    hand: u64,
    sk: u64,
    sv: u64,
    kh: u64,
    vh: u64,
    sel_stride: u32,
    pad: u32,
}
unsafe impl Args for PromoteArgs {}

impl AttnCache {
    /// Bytes of the header (hand, map, owner) of a slot cache with `slots` slots (0 for none).
    pub fn slot_head_bytes(ctx: u32, slots: u32) -> u64 {
        if slots == 0 {
            return 0;
        }
        (16 + ctx as u64 + slots as u64 * 4).next_multiple_of(256)
    }
    /// Bytes of the K and V slot planes of a cache with `slots` slots (0 for none).
    pub fn slot_planes_bytes(q8: bool, slots: u32) -> u64 {
        if slots == 0 {
            return 0;
        }
        2 * slots as u64 * 4 * Self::cell_bytes(q8)
    }
    /// Bytes of the slot block of a cache with `slots` slots (0 for none).
    pub fn slot_bytes(ctx: u32, q8: bool, slots: u32) -> u64 {
        Self::slot_head_bytes(ctx, slots) + Self::slot_planes_bytes(q8, slots)
    }
    pub fn s_hand(&self) -> u64 {
        self.slot
    }
    pub fn s_map(&self) -> u64 {
        self.slot + 16
    }
    pub fn s_owner(&self) -> u64 {
        self.s_map() + self.ctx as u64
    }
    /// Bytes of hand, map and owner: what an empty slot cache is filled over.
    pub fn s_head_bytes(&self) -> u64 {
        Self::slot_head_bytes(self.ctx, self.slots)
    }
    pub fn s_k(&self) -> u64 {
        if self.slot_planes != 0 {
            self.slot_planes
        } else {
            self.slot + self.s_head_bytes()
        }
    }
    pub fn s_v(&self) -> u64 {
        self.s_k() + self.slots as u64 * 4 * Self::cell_bytes(self.q8)
    }
    /// (map, K slots, V slots) for `attn_sparse`: zeros without a slot cache.
    pub(crate) fn slot_args(&self) -> (u64, u64, u64) {
        if self.slots == 0 {
            (0, 0, 0)
        } else {
            (self.s_map(), self.s_k(), self.s_v())
        }
    }
}

impl AttnKernels {
    /// Records `attn_promote` for `cols` columns over the selection `sel` / `nsel` of `cache` (a
    /// tiered cache with slots, deep form). The caller places the barrier before `attn_sparse`.
    pub(crate) fn record_promote(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        sel: u64,
        nsel: u64,
        cache: &AttnCache,
        cols: u32,
    ) {
        assert!(cache.slots >= SLOTS_MIN && cols <= 4);
        let k = &self.ring.as_ref().expect("ring forms")[2][cache.q8 as usize];
        r.dispatch(
            k,
            [TOP_BLOCKS / 2, cols, 1],
            &PromoteArgs {
                step,
                sel,
                nsel,
                map: cache.s_map(),
                owner: cache.s_owner(),
                hand: cache.s_hand(),
                sk: cache.s_k(),
                sv: cache.s_v(),
                kh: cache.hk(),
                vh: cache.hv(),
                sel_stride: TOP_BLOCKS + 4,
                pad: 0,
            },
        );
    }
}
