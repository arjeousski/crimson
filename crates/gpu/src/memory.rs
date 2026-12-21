//! Heaps as buffers and bump arenas.

use super::*;
mod cap;
mod keep;
#[cfg(feature = "kv-sweep")]
mod sweep;
mod view;
pub(crate) use cap::Admission;
pub use keep::DeviceKeep;
mod cgroup;
use std::sync::OnceLock;

/// XT55 cap arithmetic: shrink `(size, budget)` to a simulated card of `cap`
/// bytes; a cap at/above the card (or none) is a no-op, and the budget floors at 0.
fn capped(size: u64, budget: u64, cap: Option<u64>) -> (u64, u64) {
    match cap {
        Some(cap) if cap < size => (cap, budget.saturating_sub(size - cap)),
        _ => (size, budget),
    }
}

#[cfg(test)]
mod cap_tests {
    #[test]
    fn cap_arithmetic() {
        // no cap / cap above the card: identity
        assert_eq!(super::capped(1000, 900, None), (1000, 900));
        assert_eq!(super::capped(1000, 900, Some(2000)), (1000, 900));
        assert_eq!(super::capped(1000, 900, Some(1000)), (1000, 900));
        // cap below the card: phantom bytes leave the budget
        assert_eq!(super::capped(1000, 900, Some(600)), (600, 500));
        // others' usage beyond the cap: budget floors at 0, never wraps
        assert_eq!(super::capped(1000, 100, Some(600)), (600, 0));
    }
}
mod limits;
pub use cgroup::placement_ram;
mod report;
pub use limits::available_ram;

fn sysfs_bytes(path: &std::path::Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

impl Gpu {
    fn memory_type(&self, heap: Heap) -> Result<u32> {
        let i = match heap {
            Heap::Device => 0,
            Heap::Bar => 1,
            Heap::Host => 2,
        };
        self.memory_types[i].ok_or(Error::NoMemoryType(heap))
    }

    /// Heap index (Vulkan numbering) behind one of our heaps.
    pub fn heap_index(&self, heap: Heap) -> Result<u32> {
        Ok(self.mem_props.memory_types[self.memory_type(heap)? as usize].heap_index)
    }

    /// Current budget and usage of the heap behind `heap`.
    pub fn raw_budget(&self, heap: Heap) -> Result<HeapBudget> {
        let hi = self.heap_index(heap)? as usize;
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.pdev, &mut p2)
        };
        let heaps = p2.memory_properties.memory_heaps;
        let heap_budget = |i: usize| HeapBudget {
            size: heaps[i].size,
            budget: b.heap_budget[i],
            usage: b.heap_usage[i],
        };
        let mut result = heap_budget(hi);
        let bar = self.heap_index(Heap::Bar).ok();
        let shared = bar == self.heap_index(Heap::Device).ok();
        if heap == Heap::Device || (heap == Heap::Bar && shared) {
            let free = self.kernel_free(shared);
            // RADV subtracts all visible VRAM from the split device heap.
            // Account for other processes' visible usage separately, as before.
            if let Some(bi) = bar.filter(|_| !shared) {
                result.budget = self.admission.split_budget(
                    result,
                    heap_budget(bi as usize),
                    self.held(Heap::Bar).bytes,
                    free,
                );
            } else if let Some(free) = free {
                // Both views of a shared heap must respect total unused VRAM.
                result.budget = result.budget.min(result.usage.saturating_add(free));
            }
        } else if heap == Heap::Host
            && let Some(free) = available_ram()
        {
            result.budget = result.budget.min(result.usage.saturating_add(free));
        }
        // XT55: a --vram-cap-mib cap makes the device heaps look smaller than the
        // card is (phantom bytes above the cap subtract from the budget), so every
        // sizing consumer downstream reproduces the capped card's geometry. This
        // pre-caps the raw budgets; Admission::effective's own `.capped(cap)` stays
        // idempotent on top of it.
        if matches!(heap, Heap::Device | Heap::Bar) {
            let (size, budget) = capped(result.size, result.budget, crate::vram_cap());
            result.size = size;
            result.budget = budget;
        }
        Ok(result)
    }

    /// Read the selected PCI device after the Vulkan instance is gone.
    /// The kernel may retire the last large allocation asynchronously.
    pub fn vram_counter(&self) -> impl Fn() -> Option<u64> + use<> {
        let path = self.sysfs.as_ref().map(|p| p.join("mem_info_vram_used"));
        move || sysfs_bytes(path.as_ref()?)
    }

    /// Unused VRAM outside the host-visible window, from the kernel's counters (`mem_info_vram_*`
    /// in sysfs); `None` if they cannot be read. On a full-aperture machine (visible == total,
    /// as on the engine box since before 2026-12-11) this is ~0 and the caller branch inert.
    pub fn vram_invisible_free(&self) -> Option<u64> {
        self.kernel_free(false)
    }

    fn kernel_free(&self, shared: bool) -> Option<u64> {
        let dir = self.sysfs.as_ref()?;
        let rd = |f: &str| sysfs_bytes(&dir.join(f));
        let total = rd("mem_info_vram_total")?;
        let used = rd("mem_info_vram_used")?;
        let visible = if shared {
            None
        } else {
            Some((
                rd("mem_info_vis_vram_total")?,
                rd("mem_info_vis_vram_used")?,
            ))
        };
        Some(limits::free(total, used, visible))
    }

    /// Fails with [`Error::OutOfBudget`] unless `need + reserve` bytes are free in `heap`.
    pub fn check_budget(&self, heap: Heap, need: u64, reserve: u64) -> Result<()> {
        let b = self.budget(heap)?;
        if need.saturating_add(reserve) > b.free() {
            return Err(Error::OutOfBudget {
                heap,
                need: need.saturating_add(reserve),
                free: b.free(),
            });
        }
        Ok(())
    }

    /// What this process holds in `heap` through [`Gpu::buffer`] (arenas and staging included):
    /// live bytes and buffers, and the high-water mark of the live bytes (TODO B9).
    pub fn held(&self, heap: Heap) -> Held {
        self.held.get()[heap as usize]
    }

    fn tally(&self, heap: Heap, bytes: u64, add: bool) {
        let mut h = self.held.get();
        let t = &mut h[heap as usize];
        if add {
            t.bytes += bytes;
            t.buffers += 1;
            t.peak = t.peak.max(t.bytes);
        } else {
            t.bytes -= bytes;
            t.buffers -= 1;
        }
        self.held.set(h);
    }

    // -- buffers ------------------------------------------------------------------------------

    /// One dedicated allocation holding one buffer. `size` must be < 4 GiB. A device-heap allocation
    /// that would leave less than [`Gpu::device_keep`] of the heap's budget fails with
    /// [`Error::OutOfBudget`]: radv would grant it and amdgpu would evict buffers (ours or the
    /// compositor's) to GTT, which has hung the card twice (TODO 7.7, 2026-12-05).
    pub fn buffer(&self, heap: Heap, size: u64) -> Result<Buffer> {
        assert!(
            size > 0 && size <= ARENA_MAX,
            "buffer size {size} out of range"
        );
        if heap == Heap::Device
            || (heap == Heap::Bar && self.heap_index(heap)? == self.heap_index(Heap::Device)?)
        {
            self.check_budget(heap, size, device_keep())?;
        }
        unsafe {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            let mt = self.memory_type(heap)?;
            let buf = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(usage),
                    None,
                )
                .ctx("vkCreateBuffer")?;
            let req = self.device.get_buffer_memory_requirements(buf);
            // Recheck the actual Vulkan allocation, including driver padding.
            if let Err(e) = self.admit_buffer(heap, req.size) {
                self.device.destroy_buffer(buf, None);
                return Err(e);
            }
            assert!(req.memory_type_bits & (1 << mt) != 0);
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut prio = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
            let mut ai = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mt)
                .push_next(&mut flags);
            if self.priority && heap != Heap::Host {
                ai = ai.push_next(&mut prio);
            }
            let mem = match self.device.allocate_memory(&ai, None) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_buffer(buf, None);
                    return Err(vk_error("vkAllocateMemory", e));
                }
            };
            let mapped = self
                .device
                .bind_buffer_memory(buf, mem, 0)
                .ctx("vkBindBufferMemory")
                .and_then(|_| {
                    if heap.mapped() {
                        self.device
                            .map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                            .map(|p| p.cast::<u8>())
                            .ctx("vkMapMemory")
                    } else {
                        Ok(std::ptr::null_mut())
                    }
                });
            let ptr = match mapped {
                Ok(p) => p,
                Err(e) => {
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                    return Err(e);
                }
            };
            let addr = self
                .device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            self.tally(heap, size, true);
            if unify_arena_trace() {
                eprintln!(
                    "GPUALLOC {:?} {:.2} MiB @ 0x{:x}",
                    heap,
                    size as f64 / (1024.0 * 1024.0),
                    addr
                );
            }
            Ok(Buffer {
                buf,
                offset: 0,
                mem,
                size,
                addr,
                ptr,
                heap,
            })
        }
    }

    pub fn free(&self, b: Buffer) {
        if b.mem == vk::DeviceMemory::null() {
            return;
        }
        self.tally(b.heap, b.size, false);
        unsafe {
            self.device.destroy_buffer(b.buf, None);
            self.device.free_memory(b.mem, None);
        }
    }

    /// An arena of `size` bytes (≤ 2 GiB) for sub-allocation.
    pub fn arena(&self, heap: Heap, size: u64) -> Result<Arena> {
        Ok(Arena {
            buffer: self.buffer(heap, size)?,
            used: 0,
        })
    }
}

/// Bytes one process holds in one heap ([`Gpu::held`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Held {
    pub bytes: u64,
    pub buffers: u64,
    /// Highest `bytes` since the device was opened.
    pub peak: u64,
}

/// Largest single allocation we make (the device limit is 0xfffffffc).
pub const ARENA_MAX: u64 = 2 << 30;
/// Device-heap budget that [`Gpu::buffer`] leaves free by default: room for the desktop to
/// grow while we run. See [`device_keep`] for the resolved setting.
pub const DEVICE_KEEP: u64 = 256 << 20;

static DEVICE_KEEP_SETTING: OnceLock<u64> = OnceLock::new();

/// Names the device keep every later [`device_keep`] of this process returns, in MiB.
/// following the VRAM cap in `pick`: the first call wins.
pub fn set_device_keep(mib: u64) {
    let _ = DEVICE_KEEP_SETTING.set(mib << 20);
}

/// The device-heap budget [`Gpu::buffer`] leaves free: the value set by
/// [`set_device_keep`], else `AMD_ENGINE_DEVICE_KEEP_MIB` (MiB; invalid values are
/// ignored), else [`DEVICE_KEEP`]. Resolved once per process, like the VRAM cap:
/// smaller cards can run a smaller keep without a recompile.
pub fn device_keep() -> u64 {
    *DEVICE_KEEP_SETTING.get_or_init(|| {
        std::env::var("AMD_ENGINE_DEVICE_KEEP_MIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(|mib| mib << 20)
            .unwrap_or(DEVICE_KEEP)
    })
}

/// `MOE_UNIFY_ARENA=1` traces allocations; resolved once, not per [`Gpu::buffer`].
fn unify_arena_trace() -> bool {
    static T: OnceLock<bool> = OnceLock::new();
    *T.get_or_init(|| std::env::var("MOE_UNIFY_ARENA").is_ok_and(|v| v == "1"))
}
/// Alignment of every sub-allocation.
pub const ALIGN: u64 = 256;

/// A buffer with its own memory. Must be released with [`Gpu::free`] (no RAII: the engine owns
/// all GPU objects for the whole process lifetime).
pub struct Buffer {
    pub buf: vk::Buffer,
    pub(crate) mem: vk::DeviceMemory,
    pub(crate) offset: u64,
    pub size: u64,
    /// Device address of byte 0.
    pub addr: u64,
    pub(crate) ptr: *mut u8,
    pub heap: Heap,
}

impl Buffer {
    /// XT28 experiment (`MOE_UNIFY_ARENA=1`): a view of this buffer's memory at `off`..`off+size`.
    /// Aliases `self`'s allocation - the caller must never free the result.
    pub fn alias(&self, off: u64, size: u64) -> Buffer {
        Buffer {
            buf: self.buf,
            mem: self.mem,
            offset: self.offset + off,
            size,
            addr: self.addr + off,
            ptr: if self.ptr.is_null() {
                std::ptr::null_mut()
            } else {
                unsafe { self.ptr.add(off as usize) }
            },
            heap: self.heap,
        }
    }
}

impl Buffer {
    /// Panics unless the `size` bytes at `offset` lie inside the buffer; `what` names the operation.
    /// Every transfer is checked when it is recorded: an offset taken from the wrong base (an address
    /// that was never one, `addr - buffer.addr` wrapped) would otherwise be a page fault on the card.
    #[track_caller]
    pub fn check(&self, what: &str, offset: u64, size: u64) {
        assert!(
            offset.checked_add(size).is_some_and(|end| end <= self.size),
            "{what} out of bounds: {size} B at offset {offset:#x} of a buffer of {} B",
            self.size
        );
    }
    /// [`Buffer::check`] for a device address that a kernel will be given (push constants are not
    /// checked anywhere else): the `size` bytes at `addr` must lie inside the buffer.
    #[track_caller]
    pub fn check_addr(&self, what: &str, addr: u64, size: u64) {
        self.check(what, addr.wrapping_sub(self.addr), size);
    }
    /// Host pointer of a mapped buffer (BAR or host heap).
    pub fn mapped(&self) -> Option<*mut u8> {
        (!self.ptr.is_null()).then_some(self.ptr)
    }
    /// Mapped bytes (BAR or host heap only).
    ///
    /// # Safety
    /// The GPU must not be writing this buffer concurrently.
    pub unsafe fn bytes_mut(&mut self) -> &mut [u8] {
        assert!(!self.ptr.is_null(), "buffer is not mapped");
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size as usize) }
    }
}

/// A region inside an arena.
#[derive(Clone, Copy, Debug)]
pub struct Slice {
    pub buf: vk::Buffer,
    pub offset: u64,
    pub size: u64,
    pub addr: u64,
}

/// Bump allocator over one [`Buffer`].
pub struct Arena {
    pub buffer: Buffer,
    pub used: u64,
}

impl Arena {
    pub fn alloc(&mut self, size: u64) -> Result<Slice> {
        let off = self.used.next_multiple_of(ALIGN);
        if off + size > self.buffer.size {
            return Err(Error::ArenaFull {
                need: size,
                left: self.buffer.size.saturating_sub(off),
            });
        }
        self.used = off + size;
        Ok(Slice {
            buf: self.buffer.buf,
            offset: off,
            size,
            addr: self.buffer.addr + off,
        })
    }
    pub fn left(&self) -> u64 {
        self.buffer
            .size
            .saturating_sub(self.used.next_multiple_of(ALIGN))
    }
}

#[cfg(test)]
mod tests;
