//! Vulkan compute layer for one RDNA3 card under RADV; developed and tested on the RX 7900 XTX
//! (Navi31, gfx1100) only.
//!
//! Design (see `research/05-memory-plan.md`):
//! - One compute-only queue (two for queue-probe), one thread.
//! - No descriptor sets: every kernel gets its buffers as 64-bit device addresses in a push-constant
//!   block of at most 256 bytes. All pipelines share one pipeline layout.
//! - Memory comes from three heaps ([`Heap`]). Big allocations are carved from arenas of ≤ 2 GiB
//!   (the device limit per allocation is < 4 GiB), every sub-allocation is 256-byte aligned.
//! - Before allocating, the caller checks [`Gpu::budget`] (`VK_EXT_memory_budget`).
//! - Commands are recorded once ([`Recorder`]) and may be replayed; optional timestamps after every
//!   dispatch give a per-kernel time breakdown.
//! - A page fault on the card or a lost device ends the process's use of it ([`lost`]): every later run,
//!   upload and [`Gpu::new`] fails with [`Error::DeviceLost`]. Transfers are checked against their buffers
//!   when they are recorded.

#[cfg(not(test))]
#[macro_use(eprintln)]
extern crate stdio;

pub use ash::vk;
use std::{ffi::CStr, fmt, marker::PhantomData};

mod error;
pub mod kernels;
mod matrix;
mod memory;
pub use matrix::window_prefill;
mod pick;
pub use error::{Error, Result, lost};
use error::{FAULT_EXT, VkCtx, check_lost, vk_error};
pub use memory::*;
pub use pick::{DeviceInfo, devices, select_device, set_vram_cap, validate_device, vram_cap};
mod exec;
pub use exec::ReusableCmd;
mod staging;
#[cfg(feature = "transfer-profile")]
mod transfer;
pub use staging::*;
pub mod dma;
mod record;
pub use dma::{DmaCat, dma_enabled, dma_note, dma_snapshot};
pub mod roofline;
pub use record::*;

pub fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

/// Which memory a buffer lives in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Heap {
    /// Device-local, not host visible (the full-VRAM heap on the engine box). Weights, KV, state, scratch.
    Device,
    /// Device-local and host-visible. Mapped, coherent. (On the engine box the
    /// aperture is full-VRAM sized — BAR0 32 GiB, visible == total VRAM, a single
    /// device-local heap (verified 2026-12-11) — so Bar and Device draw on the same
    /// heap budget there; the 1 GiB window is the no-Resizable-BAR case.)
    Bar,
    /// Host memory (GTT), host-visible, cached, coherent. Staging and read-back.
    Host,
}

impl Heap {
    fn flags(self) -> vk::MemoryPropertyFlags {
        use vk::MemoryPropertyFlags as F;
        match self {
            Heap::Device => F::DEVICE_LOCAL,
            Heap::Bar => F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT,
            Heap::Host => F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
        }
    }
    fn mapped(self) -> bool {
        self != Heap::Device
    }
}

/// Budget of one heap as reported by `VK_EXT_memory_budget` (whole process view of the driver).
#[derive(Clone, Copy, Debug)]
pub struct HeapBudget {
    pub size: u64,
    pub budget: u64,
    pub usage: u64,
}
impl HeapBudget {
    pub fn free(&self) -> u64 {
        self.budget.saturating_sub(self.usage)
    }
}

pub const MAX_PUSH: usize = 256;
const QUERY_COUNT: u32 = 8192;

pub struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    pub device: ash::Device,
    pdev: vk::PhysicalDevice,
    queue: vk::Queue,
    dma_queue: vk::Queue,
    pub queue_family: u32,
    cmd_pool: vk::CommandPool,
    query_pool: vk::QueryPool,
    layout: vk::PipelineLayout,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    /// Physical device type reported by Vulkan, used for the shared RAM check.
    pub integrated: bool,
    memory_types: [Option<u32>; 3],
    /// Nanoseconds per timestamp tick.
    pub ts_period_ns: f64,
    pub ts_valid_bits: u32,
    pub name: String,
    pub driver_version: u32,
    priority: bool,
    admission: Admission,
    /// `/sys/bus/pci/devices/<address>` of this card (from `VK_EXT_pci_bus_info`): the kernel's VRAM
    /// counters, which bound [`Gpu::budget`] for the device heap.
    sysfs: Option<std::path::PathBuf>,
    #[cfg(feature = "transfer-profile")]
    transfers: std::cell::Cell<transfer::Transfers>,
    clock: std::cell::Cell<HostClock>,
    held: std::cell::Cell<[Held; 3]>,
    /// `VK_EXT_device_fault`, if the device has it: [`Gpu::run`] asks it for page faults of this process.
    fault: Option<ash::ext::device_fault::Device>,
    _single_thread: PhantomData<*const ()>,
}

/// Host-side time of every [`Gpu::run`] (and so of [`Gpu::once`]) since the device was opened
/// (TODO B4). Cumulative: callers take the difference of two readings.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct HostClock {
    /// Submissions.
    pub runs: u64,
    /// Fence creation, `vkQueueSubmit` and fence destruction.
    pub submit_s: f64,
    /// Spinning on the fence: the GPU's execution as the host sees it, plus the wake-up.
    pub wait_s: f64,
    /// Reading the timestamps back after a timed or spanned run (profiling only).
    pub stamps_s: f64,
}

impl std::ops::Sub for HostClock {
    type Output = HostClock;
    fn sub(self, o: HostClock) -> HostClock {
        HostClock {
            runs: self.runs - o.runs,
            submit_s: self.submit_s - o.submit_s,
            wait_s: self.wait_s - o.wait_s,
            stamps_s: self.stamps_s - o.stamps_s,
        }
    }
}

impl std::ops::AddAssign for HostClock {
    fn add_assign(&mut self, o: HostClock) {
        self.runs += o.runs;
        self.submit_s += o.submit_s;
        self.wait_s += o.wait_s;
        self.stamps_s += o.stamps_s;
    }
}

/// Vulkan handles have explicit destruction. Until Gpu owns them, unwind
/// partial initialization in reverse order on every error path.
struct Rollback<F: FnOnce()>(Option<F>);
impl<F: FnOnce()> Rollback<F> {
    fn disarm(mut self) {
        self.0.take();
    }
}
impl<F: FnOnce()> Drop for Rollback<F> {
    fn drop(&mut self) {
        if let Some(cleanup) = self.0.take() {
            cleanup();
        }
    }
}

impl Gpu {
    /// Opens the RDNA3 card (developed on the RX 7900 XTX) with a compute-only queue.
    pub fn new() -> Result<Gpu> {
        check_lost()?;
        unsafe {
            let entry = ash::Entry::load().map_err(|e| Error::Loader(e.to_string()))?;
            let app = vk::ApplicationInfo::default()
                .application_name(c"crimson")
                .api_version(vk::API_VERSION_1_3);
            let instance = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app),
                    None,
                )
                .ctx("vkCreateInstance")?;
            let undo_instance = Rollback(Some(|| instance.destroy_instance(None)));
            let pdev = pick::choose(&instance)?;
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
            instance.get_physical_device_properties2(pdev, &mut properties);
            let props = properties.properties;
            let name = CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            eprintln!(
                "crimson: {name}, {} {} (driver {:#x}), glslang {}",
                CStr::from_ptr(driver.driver_name.as_ptr()).to_string_lossy(),
                CStr::from_ptr(driver.driver_info.as_ptr()).to_string_lossy(),
                props.driver_version,
                env!("GLSLANG_VERSION"),
            );
            let qf = instance.get_physical_device_queue_family_properties(pdev);
            let queue_family = qf
                .iter()
                .position(|q| {
                    q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                        && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                })
                .ok_or(Error::NoComputeQueue)? as u32;

            let ext_props = instance
                .enumerate_device_extension_properties(pdev)
                .ctx("vkEnumerateDeviceExtensionProperties")?;
            let has = |n: &CStr| {
                ext_props
                    .iter()
                    .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == n)
            };
            let sysfs = has(c"VK_EXT_pci_bus_info").then(|| {
                let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut pci);
                instance.get_physical_device_properties2(pdev, &mut p2);
                std::path::PathBuf::from(format!(
                    "/sys/bus/pci/devices/{:04x}:{:02x}:{:02x}.{:x}",
                    pci.pci_domain, pci.pci_bus, pci.pci_device, pci.pci_function
                ))
            });
            let required = pick::REQUIRED
                .into_iter()
                .filter(|(ext, _)| !window_prefill() || *ext != c"VK_KHR_cooperative_matrix")
                .collect::<Vec<_>>();
            if let Some((e, purpose)) = required.iter().find(|(e, _)| !has(e)) {
                return Err(pick::missing(e, purpose, &name));
            }
            matrix::check(&entry, &instance, pdev, driver.driver_id)?;
            let mut exts: Vec<_> = required.iter().map(|(e, _)| e.as_ptr()).collect();
            let priority = has(c"VK_EXT_memory_priority");
            if priority {
                exts.push(c"VK_EXT_memory_priority".as_ptr());
            }
            let fault = has(FAULT_EXT);
            if fault {
                exts.push(FAULT_EXT.as_ptr());
            }

            let n_queues = if qf[queue_family as usize].queue_count >= 2 {
                2
            } else {
                1
            };
            let prio = [1.0f32, 0.5f32];
            if cfg!(feature = "queue-probe") && n_queues < 2 {
                return Err(Error::Missing("second compute queue for probe".into()));
            }
            let qci = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&prio[..n_queues])];
            let f10 = vk::PhysicalDeviceFeatures::default()
                .shader_int64(true)
                .shader_int16(true)
                .shader_float64(true);
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default()
                .storage_buffer16_bit_access(true)
                .uniform_and_storage_buffer16_bit_access(true);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .storage_buffer8_bit_access(true)
                .uniform_and_storage_buffer8_bit_access(true)
                .shader_int8(true)
                .shader_float16(true)
                .scalar_block_layout(true)
                .vulkan_memory_model(true)
                .vulkan_memory_model_device_scope(true)
                .host_query_reset(true)
                .timeline_semaphore(true)
                .shader_buffer_int64_atomics(true);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
                .subgroup_size_control(true)
                .compute_full_subgroups(true)
                .shader_integer_dot_product(true)
                .synchronization2(true)
                .maintenance4(true);
            let mut fprio =
                vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true);
            let mut fcm =
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let mut ffault = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
            let mut dci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&qci)
                .enabled_extension_names(&exts)
                .enabled_features(&f10)
                .push_next(&mut f11)
                .push_next(&mut f12)
                .push_next(&mut f13);
            if priority {
                dci = dci.push_next(&mut fprio);
            }
            if !window_prefill() {
                dci = dci.push_next(&mut fcm);
            }
            if fault {
                dci = dci.push_next(&mut ffault);
            }
            let device = instance
                .create_device(pdev, &dci, None)
                .ctx("vkCreateDevice")?;
            let undo_device = Rollback(Some(|| device.destroy_device(None)));
            let queue = device.get_device_queue(queue_family, 0);
            let dma_queue = if qf[queue_family as usize].queue_count >= 2 {
                device.get_device_queue(queue_family, 1)
            } else {
                queue
            };
            let cmd_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(queue_family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .ctx("vkCreateCommandPool")?;
            let undo_commands = Rollback(Some(|| device.destroy_command_pool(cmd_pool, None)));
            let query_pool = device
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(QUERY_COUNT),
                    None,
                )
                .ctx("vkCreateQueryPool")?;
            let undo_queries = Rollback(Some(|| device.destroy_query_pool(query_pool, None)));
            let pcr = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: MAX_PUSH as u32,
            }];
            let layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pcr),
                    None,
                )
                .ctx("vkCreatePipelineLayout")?;
            let undo_layout = Rollback(Some(|| device.destroy_pipeline_layout(layout, None)));
            let mem_props = instance.get_physical_device_memory_properties(pdev);
            let find = |h: Heap| {
                (0..mem_props.memory_type_count).find(|&i| {
                    mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(h.flags())
                })
            };
            let memory_types = [find(Heap::Device), find(Heap::Bar), find(Heap::Host)];
            let fault = fault.then(|| ash::ext::device_fault::Device::new(&instance, &device));
            undo_layout.disarm();
            undo_queries.disarm();
            undo_commands.disarm();
            undo_device.disarm();
            undo_instance.disarm();
            let gpu = Gpu {
                _entry: entry,
                instance,
                device,
                pdev,
                queue,
                dma_queue,
                queue_family,
                cmd_pool,
                query_pool,
                layout,
                mem_props,
                integrated: props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU,
                memory_types,
                ts_period_ns: props.limits.timestamp_period as f64,
                ts_valid_bits: qf[queue_family as usize].timestamp_valid_bits,
                name,
                driver_version: props.driver_version,
                priority,
                admission: Admission::new(driver.driver_id),
                sysfs,
                #[cfg(feature = "transfer-profile")]
                transfers: Default::default(),
                clock: Default::default(),
                held: Default::default(),
                fault,
                _single_thread: PhantomData,
            };
            if std::env::var_os("AMD_ENGINE_GPU_REPORT").is_some() {
                eprintln!(
                    "Vulkan device={:#x} type={:?} api={:#x}",
                    props.device_id, props.device_type, props.api_version
                );
                gpu.report_heaps();
            }
            Ok(gpu)
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_query_pool(self.query_pool, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
