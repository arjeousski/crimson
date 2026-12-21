//! Kernels and the command recorder.

use super::*;

pub struct Kernel {
    pub(crate) pipeline: vk::Pipeline,
    pub name: &'static str,
    pub(crate) shader: Option<std::sync::Arc<roofline::Shader>>,
}

/// Push-constant argument structs must be plain data: `#[repr(C)]`, only `u32`/`f32`/`u64` fields,
/// laid out exactly like the shader's `scalar` push-constant block.
///
/// # Safety
/// The type must have no padding bytes and no pointers/references.
pub unsafe trait Args: Copy {}
unsafe impl Args for [u32; 1] {}
unsafe impl Args for [u32; 2] {}
unsafe impl Args for [u32; 4] {}

pub struct Recorder<'g> {
    pub(crate) gpu: &'g Gpu,
    pub(crate) cb: vk::CommandBuffer,
    pub(crate) labels: Vec<&'static str>,
    /// per label: barriers recorded up to that operation (TODO K1)
    pub(crate) marks: Vec<usize>,
    pub(crate) timed: bool,
    pub(crate) bound: vk::Pipeline,
    #[cfg(feature = "transfer-profile")]
    pub(crate) copies: transfer::Copies,
    pub(crate) rf: Option<Box<roofline::Trace>>,
    pub(crate) n_dispatch: usize,
    pub(crate) n_barrier: usize,
    pub(crate) span: bool,
    /// DMA ledger category for copies recorded on this recorder (XT39); default [`DmaCat::Other`].
    pub cat: crate::dma::DmaCat,
    pub(crate) sections: bool,
}

impl<'g> Recorder<'g> {
    /// The device this recorder belongs to (e.g. to create pipelines on first use).
    pub fn gpu(&self) -> &'g Gpu {
        self.gpu
    }

    /// Timestamp 0 (start of the recording).
    pub(crate) fn stamp(&mut self) {
        unsafe {
            self.gpu.device.cmd_write_timestamp2(
                self.cb,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                self.gpu.query_pool,
                0,
            )
        };
    }

    #[inline]
    fn after(&mut self, label: &'static str) {
        if self.timed {
            self.label_stamp(label);
        }
    }

    /// End a labelled range in a diagnostic recording. Normal recordings emit
    /// no commands here. Results use the existing post-fence timing path.
    #[inline]
    pub fn section(&mut self, label: &'static str) {
        if self.sections {
            self.label_stamp(label);
        }
    }

    pub(crate) fn label_stamp(&mut self, label: &'static str) {
        self.labels.push(label);
        self.marks.push(self.n_barrier);
        let i = self.labels.len() as u32;
        // An oversized RF recording fails in finish(), before submission.
        // Skip excess writes here so no invalid command enters the buffer.
        if i >= QUERY_COUNT && self.rf.is_some() {
            return;
        }
        assert!(i < QUERY_COUNT, "too many timestamps in one recording");
        unsafe {
            self.gpu.device.cmd_write_timestamp2(
                self.cb,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                self.gpu.query_pool,
                i,
            )
        };
    }

    /// Gives the operation recorded last another label in the timings (a role of a shared kernel).
    /// The recorded commands are unchanged.
    pub fn relabel(&mut self, label: &'static str) {
        if self.timed
            && let Some(l) = self.labels.last_mut()
        {
            *l = label;
        }
    }

    /// Dispatches recorded so far.
    pub fn dispatches(&self) -> usize {
        self.n_dispatch
    }

    /// Records one dispatch of `k` with `groups` workgroups and `args` as push constants.
    pub fn dispatch<A: Args>(&mut self, k: &Kernel, groups: [u32; 3], args: &A) {
        let size = size_of::<A>();
        assert!(
            size <= MAX_PUSH && size.is_multiple_of(4),
            "push constants of {} must be ≤ 256 B, multiple of 4",
            k.name
        );
        let bytes = unsafe { std::slice::from_raw_parts(args as *const A as *const u8, size) };
        unsafe {
            let d = &self.gpu.device;
            if self.bound != k.pipeline {
                d.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, k.pipeline);
                self.bound = k.pipeline;
            }
            d.cmd_push_constants(
                self.cb,
                self.gpu.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes,
            );
            d.cmd_dispatch(self.cb, groups[0], groups[1], groups[2]);
        }
        self.n_dispatch += 1;
        if self.timed
            && let Some(rf) = self.rf.as_mut()
        {
            rf.operation(k.name, Some(k), groups, 0);
        }
        self.after(k.name);
    }

    /// Execution + memory dependency: everything before (compute or transfer) is finished and
    /// visible to everything after.
    pub fn barrier(&mut self) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        self.n_barrier += 1;
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::COMPUTE_SHADER | S::TRANSFER)
            .src_access_mask(A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE)
            .dst_stage_mask(S::COMPUTE_SHADER | S::TRANSFER)
            .dst_access_mask(
                A::SHADER_STORAGE_READ
                    | A::SHADER_STORAGE_WRITE
                    | A::TRANSFER_READ
                    | A::TRANSFER_WRITE,
            )];
        unsafe {
            self.gpu
                .device
                .cmd_pipeline_barrier2(self.cb, &vk::DependencyInfo::default().memory_barriers(&mb))
        };
    }

    /// Makes device writes visible to the host (before reading a mapped buffer after the run).
    pub fn barrier_host(&mut self) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::COMPUTE_SHADER | S::TRANSFER)
            .src_access_mask(A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE)
            .dst_stage_mask(S::HOST)
            .dst_access_mask(A::HOST_READ)];
        unsafe {
            self.gpu
                .device
                .cmd_pipeline_barrier2(self.cb, &vk::DependencyInfo::default().memory_barriers(&mb))
        };
    }

    /// Inline a small immutable lookup table in a transfer command. Vulkan
    /// captures the input at record time. The caller must fence its readers.
    pub fn update_words(&mut self, dst: &Buffer, offset: u64, bytes: &[u8]) {
        assert!(!bytes.is_empty() && bytes.len() <= 65536 && bytes.len().is_multiple_of(4));
        dst.check("inline update", offset, bytes.len() as u64);
        let at = dst
            .offset
            .checked_add(offset)
            .expect("inline update overflow");
        assert!(at.is_multiple_of(4));
        // SAFETY: range and Vulkan update alignment/length checked above.
        unsafe {
            self.gpu
                .device
                .cmd_update_buffer(self.cb, dst.buf, at, bytes);
        }
        self.after("update");
    }

    /// Copies `size` bytes; both ranges must lie inside their buffers ([`Buffer::check`]).
    #[track_caller]
    pub fn copy(&mut self, src: &Buffer, src_off: u64, dst: &Buffer, dst_off: u64, size: u64) {
        self.copy_bytes(src, src_off, dst, dst_off, size);
    }

    /// Return the size field of the Vulkan region that was actually recorded.
    #[track_caller]
    pub fn copy_bytes(
        &mut self,
        src: &Buffer,
        src_off: u64,
        dst: &Buffer,
        dst_off: u64,
        size: u64,
    ) -> u64 {
        src.check("copy source", src_off, size);
        dst.check("copy destination", dst_off, size);
        // XT39 ledger: PCIe DMA only — exactly one side in host memory (GTT). Device<->Bar is
        // intra-card copy-engine traffic and stays out of the ledger.
        if (src.heap == crate::Heap::Host) != (dst.heap == crate::Heap::Host) {
            crate::dma::dma_note(self.cat, size);
        }
        let region = vk::BufferCopy {
            src_offset: src.offset + src_off,
            dst_offset: dst.offset + dst_off,
            size,
        };
        unsafe {
            self.gpu
                .device
                .cmd_copy_buffer(self.cb, src.buf, dst.buf, &[region])
        };
        #[cfg(feature = "transfer-profile")]
        self.copies.add(src.heap, dst.heap, size);
        if self.timed
            && let Some(rf) = self.rf.as_mut()
        {
            rf.operation("copy", None, [0; 3], size);
        }
        self.after("copy");
        region.size
    }

    /// Raw-handle copy; no heap info available, so counted unconditionally — every current user
    /// is a genuine host->device expert-weight transfer (XT39 ledger).
    pub fn copy_raw(
        &mut self,
        src: vk::Buffer,
        src_off: u64,
        dst: vk::Buffer,
        dst_off: u64,
        size: u64,
    ) {
        crate::dma::dma_note(self.cat, size);
        self.copy_raw_at(src, src_off, dst, dst_off, size);
    }

    fn copy_raw_at(
        &mut self,
        src: vk::Buffer,
        src_off: u64,
        dst: vk::Buffer,
        dst_off: u64,
        size: u64,
    ) {
        let region = vk::BufferCopy {
            src_offset: src_off,
            dst_offset: dst_off,
            size,
        };
        unsafe {
            self.gpu
                .device
                .cmd_copy_buffer(self.cb, src, dst, &[region])
        };
        #[cfg(feature = "transfer-profile")]
        self.copies.add(src.heap, dst.heap, size);
        if self.timed
            && let Some(rf) = self.rf.as_mut()
        {
            rf.operation("copy", None, [0; 3], size);
        }
        self.after("copy");
    }

    /// Fills `size` bytes (multiple of 4) at `offset` with the 32-bit pattern `value`; the range must
    /// lie inside the buffer ([`Buffer::check`]).
    #[track_caller]
    pub fn fill(&mut self, dst: &Buffer, offset: u64, size: u64, value: u32) {
        dst.check("fill", offset, size);
        unsafe {
            self.gpu
                .device
                .cmd_fill_buffer(self.cb, dst.buf, dst.offset + offset, size, value)
        };
        if self.timed
            && let Some(rf) = self.rf.as_mut()
        {
            rf.operation("fill", None, [0; 3], size);
        }
        self.after("fill");
    }

    pub fn finish(mut self) -> Result<Commands<'g>> {
        if let Some(rf) = self.rf.as_mut() {
            rf.finish(self.n_dispatch, self.n_barrier);
        }
        if self.span {
            self.timed = true;
            self.after("span");
        }
        unsafe {
            self.gpu
                .device
                .end_command_buffer(self.cb)
                .ctx("vkEndCommandBuffer")?
        };
        let cmd = Commands {
            rf: self.rf,
            gpu: self.gpu,
            cb: self.cb,
            labels: self.labels,
            marks: self.marks,
            timed: self.timed,
            #[cfg(feature = "transfer-profile")]
            copies: self.copies,
            n_dispatch: self.n_dispatch,
            n_barrier: self.n_barrier,
            submitted: std::sync::atomic::AtomicBool::new(false),
        };
        if cmd.rf.is_some() {
            check_query_budget(cmd.labels.len())?;
        }
        Ok(cmd)
    }
}

/// A finished command buffer; can be submitted any number of times with [`Gpu::run`].
pub struct Commands<'g> {
    pub(crate) gpu: &'g Gpu,
    pub(crate) cb: vk::CommandBuffer,
    pub(crate) labels: Vec<&'static str>,
    pub(crate) marks: Vec<usize>,
    pub(crate) timed: bool,
    #[cfg(feature = "transfer-profile")]
    pub(crate) copies: transfer::Copies,
    pub(crate) rf: Option<Box<roofline::Trace>>,
    pub(crate) n_dispatch: usize,
    pub(crate) n_barrier: usize,
    /// Set by [`Gpu::submit_async`] once the buffer is in flight without a fence;
    /// [`Drop`] then waits for device idle before returning it to the pool (XT53).
    pub(crate) submitted: std::sync::atomic::AtomicBool,
}

impl Commands<'_> {
    /// Kernel dispatches recorded (timed or not).
    pub fn dispatches(&self) -> usize {
        self.n_dispatch
    }
    /// Compute barriers recorded ([`Recorder::barrier`]).
    pub fn barriers(&self) -> usize {
        self.n_barrier
    }
}

impl Drop for Commands<'_> {
    fn drop(&mut self) {
        if self.submitted.load(std::sync::atomic::Ordering::Acquire) {
            // XT53: submitted via `submit_async` and dropped before the caller awaited
            // the signal — the buffer may still be executing. Wait for the device so the
            // pool cannot hand it to a recording that would overwrite in-flight work (the
            // XT52 route-B device-lost class). Device-idle rather than a stored semaphore
            // wait: the caller may already have destroyed the signal by drop time. This
            // turns silent corruption into an observable stall on the misuse path.
            unsafe {
                let _ = self.gpu.device.device_wait_idle();
            }
        }
        unsafe {
            self.gpu
                .device
                .free_command_buffers(self.gpu.cmd_pool, &[self.cb])
        };
    }
}

/// GPU time per recorded operation (time since the previous timestamp, so barrier waits are
/// charged to the following operation).
#[derive(Debug, Clone)]
pub struct Timings {
    pub total_us: f64,
    pub each: Vec<(&'static str, f64)>,
    /// Per entry of `each`: compute barriers recorded since the entry before it.
    pub barriers: Vec<usize>,
}

impl Timings {
    /// Sum and count per label, sorted by total time, largest first.
    pub fn by_label(&self) -> Vec<(&'static str, f64, usize)> {
        let mut m: Vec<(&'static str, f64, usize)> = Vec::new();
        for &(l, t) in &self.each {
            match m.iter_mut().find(|e| e.0 == l) {
                Some(e) => {
                    e.1 += t;
                    e.2 += 1;
                }
                None => m.push((l, t, 1)),
            }
        }
        m.sort_by(|a, b| b.1.total_cmp(&a.1));
        m
    }
}

fn check_query_budget(labels: usize) -> Result<()> {
    // Stamp zero is recorded separately before the first dispatch.
    if labels >= QUERY_COUNT as usize {
        return Err(Error::Missing(format!(
            "RF submission needs {} GPU queries, limit {QUERY_COUNT}",
            labels.saturating_add(1)
        )));
    }
    Ok(())
}

#[test]
fn rf_query_limit_includes_open_and_close() {
    assert!(check_query_budget(QUERY_COUNT as usize - 1).is_ok());
    assert!(check_query_budget(QUERY_COUNT as usize).is_err());
    assert!(check_query_budget(usize::MAX).is_err());
}
