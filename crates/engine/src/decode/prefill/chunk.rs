//! Choose the serving chunk on each load, after the decoder and draft shortlist are resident.

use super::*;

const LARGE: u32 = 2048;

pub(super) fn is_xtx(name: &str) -> bool {
    name.split_once(" (")
        .map_or(name, |(model, _)| model)
        .ends_with("RX 7900 XTX")
}

/// The first 2,048 cells use paired attention in the plain form. A batch that
/// starts there must fit before the switch to ring kernels, including the
/// hysteresis for replay and a final 64-cell attention round.
pub(super) fn ring_batch(hot: u32) -> u32 {
    let first = 4 * TOP_BLOCKS + ATT_ROUND;
    crate::attn::shallow_limit(hot).saturating_sub(crate::attn::HOT_MIN + first)
}

fn candidates(chunk: u32, hot: u32, limit: u32) -> Vec<u32> {
    [BATCH_MAX, BATCH_MAX / 2]
        .into_iter()
        .filter(|&b| b > chunk && b <= limit && Decoder::batch_fits_ring(chunk, b, hot))
        .chain([chunk])
        .collect()
}

fn server_chunk(name: &str, format: PrefillFormat, fits: impl FnOnce() -> bool) -> u32 {
    let model = name.split_once(" (").map_or(name, |(model, _)| model);
    // RX 7900 XTX upstream, plus the 7900 XT in this fork: measured best on
    // both, and the fits() budget check is what keeps a smaller card safe.
    let big = is_xtx(name) || model.ends_with("RX 7900 XT");
    if big && format == PrefillFormat::F16 && fits() {
        LARGE
    } else {
        1024
    }
}

impl Decoder<'_> {
    /// Mapped prefill inputs and positions, separate from the device scratch.
    pub fn prefill_bar_bytes(n: u32) -> u64 {
        rounds_offset(n) + 16 * u64::from(n / ATT_ROUND) + u64::from(n) * 2048 * 4
    }

    /// Current and prefetched host PLE rows coexist for each active sequence.
    pub fn prefill_gather_bytes(batch: u32, seqs: usize) -> u64 {
        2 * seqs as u64 * u64::from(batch) * model::ple::WIDTH as u64 * 4
    }

    /// Only explicit overrides are known before loading a model.
    pub fn prefill_chunk() -> Option<u32> {
        format::configured_chunk()
    }

    pub fn preferred_chunk(name: &str) -> u32 {
        Self::prefill_chunk().unwrap_or_else(|| server_chunk(name, prefill_format(), || true))
    }

    /// The plain chunk always remains available. A joined call must fit
    /// before the dense attention kernels change reduction order.
    pub fn batch_fits_ring(chunk: u32, batch: u32, hot: u32) -> bool {
        batch == chunk
            || (matches!(chunk, 1024 | 2048)
                && matches!(batch, 4096 | 8192)
                && batch <= ring_batch(hot))
    }

    /// Legal expert batch widths, largest first. The last entry is
    /// the plain chunk, including zero for a window-only configuration.
    pub fn batch_candidates(name: &str, chunk: u32, hot: u32) -> Vec<u32> {
        let target = match format::configured_batch() {
            Some(n) => n,
            None if chunk == LARGE && is_xtx(name) => BATCH_MAX,
            None => 0,
        };
        candidates(chunk, hot, format::batch_for(target, chunk))
    }

    /// Keep this scope alive from scratch allocation through decoder teardown.
    #[must_use]
    pub fn select_server_chunk(&self) -> impl Drop + use<> {
        self.select_planned_chunk(None)
    }

    /// Use the exact preflight choice for a budgeted load.
    pub fn select_planned_chunk(&self, planned: Option<u32>) -> impl Drop + use<> {
        self.select_with_headroom(planned, 0)
    }

    /// Reserve room for optional dynamic state before promoting the chunk.
    /// Placement and explicit overrides have already fixed their chunk.
    #[must_use]
    pub fn select_with_headroom(&self, planned: Option<u32>, private: u64) -> impl Drop + use<> {
        self.select_with_batch(planned, planned, private)
    }

    /// Constrain both widths to the admitted plan. Unplanned loads and
    /// explicit batch overrides still have to pass the live heap checks.
    #[must_use]
    pub fn select_with_batch(
        &self,
        planned: Option<u32>,
        admitted: Option<u32>,
        private: u64,
    ) -> impl Drop + use<> {
        assert!(self.pf.is_none());
        let room = |chunk: u32, batch: u32| {
            Self::prefill_batch_plan_on(Some(&self.gpu.name), self.ctx, self.kv_hot, chunk, batch)
                .bytes()
                .checked_add(private)
                .is_some_and(|need| fits(self.gpu, need, batch).unwrap_or(false))
        };
        let n = planned
            .or_else(format::configured_chunk)
            .unwrap_or_else(|| {
                server_chunk(&self.gpu.name, prefill_format(), || {
                    let fits = room(LARGE, LARGE);
                    if !fits {
                        eprintln!(
                            "engine: insufficient prefill budget for 2048 tokens, using 1024"
                        );
                    }
                    fits
                })
            });
        let hot = self.kv_hot().unwrap_or(self.ctx);
        let mut batch = n;
        let widths = Self::batch_candidates(&self.gpu.name, n, hot);
        if widths[0] < BATCH_MAX
            && is_xtx(&self.gpu.name)
            && n == LARGE
            && format::configured_batch().is_none()
        {
            eprintln!(
                "engine: prefill expert batches limited to {} by ring ({hot}) or arithmetic",
                widths[0]
            );
        }
        for b in widths.into_iter().take_while(|&b| b > n) {
            let reason = if self.gpu.integrated {
                "shared system memory"
            } else if b > admitted.unwrap_or(BATCH_MAX) {
                "placement budget"
            } else if !gather_fits(gpu::placement_ram(), b, self.seq_count()) {
                "free system RAM for PLE"
            } else if !room(n, b) {
                "free device or BAR budget"
            } else {
                batch = b;
                break;
            };
            eprintln!("engine: skipping {b}-token expert batch ({reason})");
        }
        eprintln!("engine: prefill chunk {n}, expert batch {batch}");
        format::Load::start(n, batch)
    }
}

fn gather_fits(ram: Option<u64>, batch: u32, seqs: usize) -> bool {
    ram.is_some_and(|free| free >= HOST_KEEP + Decoder::prefill_gather_bytes(batch, seqs))
}

fn fits(gpu: &Gpu, scratch: u64, tokens: u32) -> Result<bool> {
    let device = gpu.budget(Heap::Device)?.free();
    let shared = gpu.heap_index(Heap::Bar)? == gpu.heap_index(Heap::Device)?;
    let bar = if shared {
        None
    } else {
        Some(gpu.budget(Heap::Bar)?.free())
    };
    Ok(has_room_with_keep(
        scratch,
        tokens,
        device,
        bar,
        gpu.device_keep(),
    ))
}

// The token positions and host-written PLE rows live in BAR. With resizable BAR these
// can share the same heap as scratch. Always leave the allocator's device reserve.
fn has_room_with_keep(
    scratch: u64,
    tokens: u32,
    device_free: u64,
    bar_free: Option<u64>,
    keep: u64,
) -> bool {
    let bar = Decoder::prefill_bar_bytes(tokens).next_multiple_of(gpu::ALIGN);
    let Some(device) = scratch.checked_add(keep) else {
        return false;
    };
    match bar_free {
        None => device
            .checked_add(bar)
            .is_some_and(|need| device_free >= need),
        Some(free) => device_free >= device && free >= bar,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn has_room(scratch: u64, tokens: u32, free: u64, bar: Option<u64>) -> bool {
        has_room_with_keep(scratch, tokens, free, bar, gpu::DEVICE_KEEP)
    }

    #[test]
    fn only_promote_xtx_f16_when_it_fits() {
        let xtx = "AMD Radeon RX 7900 XTX (RADV NAVI31)";
        assert_eq!(server_chunk(xtx, PrefillFormat::F16, || true), 2048);
        assert_eq!(server_chunk(xtx, PrefillFormat::F16, || false), 1024);
        for f in [PrefillFormat::Split, PrefillFormat::Dense] {
            assert_eq!(server_chunk(xtx, f, || unreachable!()), 1024);
        }
        for name in ["RX 7900 XTXM", "AMD Radeon AI PRO R9700"] {
            assert_eq!(
                server_chunk(name, PrefillFormat::F16, || unreachable!()),
                1024
            );
        }
    }

    #[test]
    fn promote_xt_f16_when_it_fits() {
        let xt = "AMD Radeon RX 7900 XT (RADV NAVI31)";
        assert_eq!(server_chunk(xt, PrefillFormat::F16, || true), 2048);
        assert_eq!(server_chunk(xt, PrefillFormat::F16, || false), 1024);
        for f in [PrefillFormat::Split, PrefillFormat::Dense] {
            assert_eq!(server_chunk(xt, f, || unreachable!()), 1024);
        }
    }

    #[test]
    fn respect_both_heap_layouts_and_device_reserve() {
        let scratch = 420 << 20;
        let need = scratch + gpu::device_keep();
        let bar = Some(32 << 20);
        assert!(has_room(scratch, LARGE, need, bar));
        let private = 230 << 20;
        assert!(!has_room(scratch + private, LARGE, need, bar));
        assert!(has_room(scratch + private, LARGE, need + private, bar));
        assert!(!has_room(u64::MAX, LARGE, u64::MAX, None));
        assert!(!has_room(scratch, LARGE, need - 1, bar));
        assert!(!has_room(scratch, LARGE, need, Some(16 << 20)));
        assert!(!has_room(scratch, LARGE, need, None));
        assert!(has_room(scratch, LARGE, need + (32 << 20), None));
    }

    #[test]
    fn optional_batch_needs_space_for_both_gathers_per_seat() {
        let need = HOST_KEEP + 2 * 2 * 8192 * 2048 * 4;
        assert!(gather_fits(Some(need), 8192, 2));
        assert!(!gather_fits(Some(need - 1), 8192, 2));
        assert!(gather_fits(Some(need - 1), 4096, 2));
        assert!(gather_fits(Some(need - 1), 8192, 1));
        assert!(!gather_fits(None, 8192, 1));
    }

    #[test]
    fn exact_ring_minimum_and_overrides() {
        for b in [4096, 8192] {
            let min = b + 6208;
            assert_eq!(ring_batch(min - 1), b - 1);
            assert_eq!(ring_batch(min), b);
            assert_eq!(ring_batch(min + 1), b + 1);
            assert!(candidates(LARGE, min - 1, b)[0] < b);
            assert_eq!(candidates(LARGE, min, b)[0], b);
            assert_eq!(candidates(LARGE, min + 1, b)[0], b);
            assert_eq!(candidates(LARGE, min.next_multiple_of(1024), b)[0], b);
        }
        assert_eq!(candidates(LARGE, 262144, 0), [LARGE]);
        assert_eq!(candidates(LARGE, 262144, 4096), [4096, LARGE]);
        assert_eq!(candidates(LARGE, 262144, 8192), [8192, 4096, LARGE]);
        assert_eq!(candidates(LARGE, 0, 8192), [LARGE]);
    }

    #[test]
    fn reserve_counts_once_per_device_and_bar_is_charged_at_actual_width() {
        for batch in [LARGE, 4096, BATCH_MAX] {
            let bytes = Decoder::prefill_batch_plan(262144, LARGE, batch).bytes();
            let need = bytes + gpu::DEVICE_KEEP;
            let bar = Decoder::prefill_bar_bytes(batch).next_multiple_of(gpu::ALIGN);
            assert!(has_room(bytes, batch, need, Some(bar)));
            assert!(!has_room(bytes, batch, need, Some(bar - 1)));
            assert!(!has_room(bytes, batch, need - 1, Some(bar)));
            assert!(has_room(bytes, batch, need + bar, None));
            assert!(!has_room(bytes, batch, need + bar - 1, None));
            println!("batch {batch}: device {bytes} bar {bar}");
        }
    }
}
