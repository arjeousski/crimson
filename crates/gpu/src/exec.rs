//! Kernel creation, recording, running and host transfers on [`Gpu`].

use super::*;
#[cfg(feature = "queue-probe")]
mod probe;

pub struct ReusableCmd {
    cb: vk::CommandBuffer,
    fence: vk::Fence,
}

impl Gpu {
    /// Creates a compute pipeline. `subgroup` is 32 or 64 (wave size, required and full);
    /// `spec` sets specialization constants 0, 1, … in order.
    pub fn kernel(
        &self,
        name: &'static str,
        spv: &[u8],
        subgroup: u32,
        spec: &[u32],
    ) -> Result<Kernel> {
        unsafe {
            let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))
                .map_err(|e| Error::Shader(e.to_string()))?;
            if window_prefill() && matrix::cooperative(&code) {
                return Err(Error::Missing(format!(
                    "{name} needs cooperative matrices, disabled by AMD_ENGINE_NO_WMMA"
                )));
            }
            let module = self
                .device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
                .ctx("vkCreateShaderModule")?;
            let entries: Vec<vk::SpecializationMapEntry> = (0..spec.len())
                .map(|i| vk::SpecializationMapEntry {
                    constant_id: i as u32,
                    offset: 4 * i as u32,
                    size: 4,
                })
                .collect();
            let data: Vec<u8> = spec.iter().flat_map(|v| v.to_le_bytes()).collect();
            let si = vk::SpecializationInfo::default()
                .map_entries(&entries)
                .data(&data);
            let mut rss = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(subgroup);
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                .specialization_info(&si)
                .push_next(&mut rss);
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.layout)];
            let r = self
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &ci, None);
            self.device.destroy_shader_module(module, None);
            let pipeline = r.map_err(|(_, e)| vk_error("vkCreateComputePipelines", e))?[0];
            Ok(Kernel {
                pipeline,
                name,
                shader: roofline::Shader::capture(spv, &code, subgroup, spec),
            })
        }
    }

    pub fn destroy_kernel(&self, k: Kernel) {
        unsafe { self.device.destroy_pipeline(k.pipeline, None) }
    }

    // -- commands -----------------------------------------------------------------------------

    /// Starts recording a command buffer. With `timed`, a timestamp is written at the start and
    /// after every dispatch / copy (at most 8191 per recording).
    /// Like [`Gpu::record`] with timestamps only at the start and the end: the GPU time of the whole
    /// recording without the serialising effect of a timestamp after every dispatch.
    pub fn record_span(&self) -> Result<Recorder<'_>> {
        self.timestamp_mask()?;
        let mut r = self.record(false)?;
        if r.span {
            return Ok(r);
        }
        unsafe {
            self.device
                .cmd_reset_query_pool(r.cb, self.query_pool, 0, QUERY_COUNT);
        }
        r.stamp();
        r.span = true;
        Ok(r)
    }

    /// Timestamp selected ranges only, leaving untimed dispatches undisturbed.
    /// The final span closes the recording and includes any remaining work.
    pub fn record_sections(&self) -> Result<Recorder<'_>> {
        let mut r = self.record_span()?;
        r.sections = true;
        Ok(r)
    }

    pub fn record(&self, timed: bool) -> Result<Recorder<'_>> {
        if timed || cfg!(feature = "transfer-profile") {
            self.timestamp_mask()?;
        }
        unsafe {
            let cb = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.cmd_pool)
                        .command_buffer_count(1),
                )
                .ctx("vkAllocateCommandBuffers")?[0];
            self.device
                .begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                .ctx("vkBeginCommandBuffer")?;
            let mut r = Recorder {
                gpu: self,
                cb,
                labels: Vec::new(),
                timed,
                bound: vk::Pipeline::null(),
                #[cfg(feature = "transfer-profile")]
                copies: Default::default(),
                n_dispatch: 0,
                n_barrier: 0,
                marks: Vec::new(),
                sections: false,
                rf: None,
                span: cfg!(feature = "transfer-profile") && !timed,
                cat: crate::dma::DmaCat::Other,
            };
            if timed || r.span {
                self.device
                    .cmd_reset_query_pool(cb, self.query_pool, 0, QUERY_COUNT);
                r.stamp();
            }
            Ok(r)
        }
    }

    /// Submits a finished recording and waits for it. Returns per-label GPU times if timed.
    ///
    /// Fails with [`Error::DeviceLost`], without submitting, once the card is lost to this process
    /// ([`lost`]); and after the run if anything of this process has page-faulted on the card, which a
    /// completed fence does not tell.
    pub fn run(&self, c: &Commands<'_>) -> Result<Option<Timings>> {
        self.run_with(c, |fence| unsafe {
            self.device
                .queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&[c.cb])],
                    fence,
                )
                .ctx("vkQueueSubmit")
        })
    }

    fn run_with(
        &self,
        c: &Commands<'_>,
        submit: impl FnOnce(vk::Fence) -> Result<()>,
    ) -> Result<Option<Timings>> {
        check_lost()?;
        let t0 = std::time::Instant::now();
        let mut t_wait = t0;
        let mut waited = std::time::Duration::ZERO;
        unsafe {
            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .ctx("vkCreateFence")?;
            let r = submit(fence);
            let w = r.and_then(|_| {
                t_wait = std::time::Instant::now();
                // Polling can exhaust a fractional CPU quota before the next submission.
                // Compile just one wait policy so the normal path has no runtime switch.
                #[cfg(feature = "blocking-wait")]
                let w = self
                    .device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .ctx("vkWaitForFences");
                #[cfg(not(feature = "blocking-wait"))]
                let w = loop {
                    match self.device.get_fence_status(fence) {
                        Ok(true) => break Ok(()),
                        Ok(false) => std::hint::spin_loop(),
                        Err(e) => break Err(vk_error("vkGetFenceStatus", e)),
                    }
                };
                waited = t_wait.elapsed();
                w
            });
            self.device.destroy_fence(fence, None);
            let mut k = self.clock.get();
            k.runs += 1;
            k.wait_s += waited.as_secs_f64();
            k.submit_s += (t0.elapsed() - waited).as_secs_f64();
            self.clock.set(k);
            w?;
        }
        self.check_fault()?;
        if !c.timed {
            return Ok(None);
        }
        let n = c.labels.len() + 1;
        let mask = self.timestamp_mask()?;
        check_span(mask, self.ts_period_ns, t0.elapsed().as_secs_f64() * 1e9)?;
        let mut ts = vec![[0u64; 2]; n];
        let t_stamps = std::time::Instant::now();
        unsafe {
            self.device
                .get_query_pool_results(
                    self.query_pool,
                    0,
                    &mut ts,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
                )
                .ctx("vkGetQueryPoolResults")?;
        }
        let mut k = self.clock.get();
        k.stamps_s += t_stamps.elapsed().as_secs_f64();
        self.clock.set(k);
        validate_stamps(&ts, mask)?;
        let us =
            |a: [u64; 2], b: [u64; 2]| ticks(a[0], b[0], mask) as f64 * self.ts_period_ns / 1000.0;
        #[cfg(feature = "transfer-profile")]
        self.completed(c, us(ts[0], ts[n - 1]));
        Ok(Some(Timings {
            total_us: us(ts[0], ts[n - 1]),
            each: c
                .labels
                .iter()
                .enumerate()
                .map(|(i, l)| (*l, us(ts[i], ts[i + 1])))
                .collect(),
            barriers: (0..c.marks.len())
                .map(|i| c.marks[i] - if i > 0 { c.marks[i - 1] } else { 0 })
                .collect(),
        }))
    }

    /// Host time of all runs so far (see [`HostClock`]).
    pub fn clock(&self) -> HostClock {
        self.clock.get()
    }

    /// Records, runs and frees a one-off command buffer.
    pub fn once(&self, f: impl FnOnce(&mut Recorder<'_>)) -> Result<()> {
        let mut r = self.record(false)?;
        f(&mut r);
        let c = r.finish()?;
        self.run(&c)?;
        Ok(())
    }

    /// Allocates a reusable command buffer + fence for repeated short submissions.
    pub fn reusable(&self) -> Result<ReusableCmd> {
        unsafe {
            let cb = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .ctx("vkAllocateCommandBuffers")?[0];
            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .ctx("vkCreateFence")?;
            Ok(ReusableCmd { cb, fence })
        }
    }

    /// Records into `rc`, submits, and spins until completion without allocating.
    pub fn run_reusable(&self, rc: &ReusableCmd, f: impl FnOnce(&mut Recorder<'_>)) -> Result<()> {
        let t0 = std::time::Instant::now();
        let mut t_wait = t0;
        let mut waited = std::time::Duration::ZERO;
        unsafe {
            self.device
                .reset_command_buffer(rc.cb, vk::CommandBufferResetFlags::empty())
                .ctx("vkResetCommandBuffer")?;
            self.device.reset_fences(&[rc.fence]).ctx("vkResetFences")?;
            self.device
                .begin_command_buffer(
                    rc.cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .ctx("vkBeginCommandBuffer")?;
            let mut r = Recorder {
                gpu: self,
                cb: rc.cb,
                labels: Vec::new(),
                marks: Vec::new(),
                timed: false,
                bound: vk::Pipeline::null(),
                rf: None,
                n_dispatch: 0,
                n_barrier: 0,
                span: false,
                cat: crate::dma::DmaCat::Other,
                sections: false,
            };
            f(&mut r);
            self.device
                .end_command_buffer(rc.cb)
                .ctx("vkEndCommandBuffer")?;
            let cbs = [rc.cb];
            let res = self
                .device
                .queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&cbs)],
                    rc.fence,
                )
                .ctx("vkQueueSubmit");
            let w = res.and_then(|_| {
                t_wait = std::time::Instant::now();
                let w = loop {
                    match self.device.get_fence_status(rc.fence) {
                        Ok(true) => break Ok(()),
                        Ok(false) => std::hint::spin_loop(),
                        Err(e) => {
                            break Err(Error::Vk {
                                call: "vkGetFenceStatus",
                                result: e,
                            });
                        }
                    }
                };
                waited = t_wait.elapsed();
                w
            });
            let mut k = self.clock.get();
            k.runs += 1;
            k.wait_s += waited.as_secs_f64();
            k.submit_s += (t0.elapsed() - waited).as_secs_f64();
            self.clock.set(k);
            w?;
        }
        Ok(())
    }

    pub fn destroy_reusable(&self, rc: ReusableCmd) {
        unsafe {
            self.device.destroy_fence(rc.fence, None);
            self.device.free_command_buffers(self.cmd_pool, &[rc.cb]);
        }
    }

    pub fn timeline_semaphore(&self, initial: u64) -> Result<vk::Semaphore> {
        let mut tci = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(initial);
        let ci = vk::SemaphoreCreateInfo::default().push_next(&mut tci);
        unsafe {
            self.device
                .create_semaphore(&ci, None)
                .ctx("vkCreateSemaphore")
        }
    }

    pub fn destroy_semaphore(&self, sem: vk::Semaphore) {
        unsafe { self.device.destroy_semaphore(sem, None) };
    }

    pub fn submit_async(
        &self,
        c: &Commands<'_>,
        dma: bool,
        wait: Option<(vk::Semaphore, u64)>,
        signal: Option<(vk::Semaphore, u64)>,
    ) -> Result<()> {
        let q = if dma { self.dma_queue } else { self.queue };
        let cbs = [c.cb];
        let mut wait_sems = [vk::Semaphore::null()];
        let mut wait_vals = [0u64];
        let wait_stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let n_wait = if let Some((s, v)) = wait {
            wait_sems[0] = s;
            wait_vals[0] = v;
            1
        } else {
            0
        };
        let mut sig_sems = [vk::Semaphore::null()];
        let mut sig_vals = [0u64];
        let n_sig = if let Some((s, v)) = signal {
            sig_sems[0] = s;
            sig_vals[0] = v;
            1
        } else {
            0
        };
        let mut tsi = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_vals[..n_wait])
            .signal_semaphore_values(&sig_vals[..n_sig]);
        let mut si = vk::SubmitInfo::default()
            .command_buffers(&cbs)
            .push_next(&mut tsi);
        if n_wait > 0 {
            si = si
                .wait_semaphores(&wait_sems[..n_wait])
                .wait_dst_stage_mask(&wait_stages[..n_wait]);
        }
        if n_sig > 0 {
            si = si.signal_semaphores(&sig_sems[..n_sig]);
        }
        unsafe {
            self.device
                .queue_submit(q, &[si], vk::Fence::null())
                .ctx("vkQueueSubmit")?
        };
        // XT53: the buffer is now in flight without a fence — `Commands::drop` waits for
        // device idle before freeing it if the caller never awaits the signal.
        c.submitted
            .store(true, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    pub fn wait_semaphore(&self, sem: vk::Semaphore, value: u64) -> Result<()> {
        let sems = [sem];
        let vals = [value];
        let wi = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        unsafe {
            self.device
                .wait_semaphores(&wi, u64::MAX)
                .ctx("vkWaitSemaphores")
        }
    }

    pub fn wait_idle(&self) {
        unsafe {
            let _ = self.device.device_wait_idle();
        }
    }

    /// Copies `data` into `dst` at `offset` through host staging (any heap, ≤ 4 GiB per call).
    pub fn upload(&self, st: &mut Staging, dst: &Buffer, offset: u64, data: &[u8]) -> Result<()> {
        st.upload(self, dst, offset, data)
    }

    /// Reads `out.len()` bytes from `src` at `offset`.
    #[track_caller]
    pub fn download(&self, src: &Buffer, offset: u64, out: &mut [u8]) -> Result<()> {
        src.check("download", offset, out.len() as u64);
        if src.heap.mapped() {
            #[cfg(feature = "transfer-profile")]
            if src.heap == Heap::Bar {
                let mut v = self.transfers.get();
                v.bar_download += out.len() as u64;
                self.transfers.set(v);
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.ptr.add(offset as usize),
                    out.as_mut_ptr(),
                    out.len(),
                )
            };
            return Ok(());
        }
        let st = self.buffer(Heap::Host, out.len() as u64)?;
        let r = self.once(|r| r.copy(src, offset, &st, 0, out.len() as u64));
        if r.is_ok() {
            unsafe { std::ptr::copy_nonoverlapping(st.ptr, out.as_mut_ptr(), out.len()) };
        }
        self.free(st);
        r
    }
}

impl Gpu {
    fn timestamp_mask(&self) -> Result<u64> {
        mask_for(self.ts_valid_bits, self.ts_period_ns)
    }
}

fn mask_for(bits: u32, period_ns: f64) -> Result<u64> {
    if !(1..=64).contains(&bits) || !period_ns.is_finite() || period_ns <= 0.0 {
        return Err(Error::Missing(format!(
            "unsupported queue timestamps bits={bits} period_ns={period_ns}"
        )));
    }
    Ok(u64::MAX >> (64 - bits))
}

fn check_span(mask: u64, period_ns: f64, bound_ns: f64) -> Result<()> {
    // The host interval encloses queue submission through fence completion.
    // Once a full modulus can fit, the two end stamps are ambiguous.
    if bound_ns >= (mask as f64 + 1.) * period_ns {
        return Err(Error::Missing(
            "ambiguous timestamp wrap in submission".into(),
        ));
    }
    Ok(())
}

fn ticks(start: u64, end: u64, mask: u64) -> u64 {
    end.wrapping_sub(start) & mask
}

fn validate_stamps(ts: &[[u64; 2]], mask: u64) -> Result<()> {
    if ts.iter().any(|q| q[1] == 0) {
        return Err(Error::Missing(
            "timestamp unavailable after submission fence".into(),
        ));
    }
    let elapsed = ts
        .windows(2)
        .map(|w| u128::from(ticks(w[0][0], w[1][0], mask)))
        .sum::<u128>();
    if elapsed > u128::from(mask) {
        return Err(Error::Missing("ambiguous or unordered timestamps".into()));
    }
    Ok(())
}

#[test]
fn timestamp_width_wrap_and_availability() {
    for bits in [0, 65] {
        assert!(mask_for(bits, 1.).is_err());
    }
    for p in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(mask_for(64, p).is_err());
    }
    let mask = mask_for(36, 10.).unwrap();
    assert_eq!(ticks(mask - 2, (1 << 63) | 3, mask), 6);
    assert_eq!(ticks(u64::MAX, 0, mask_for(64, 1.).unwrap()), 1);
    assert!(check_span(mask, 10., (mask + 1) as f64 * 10.).is_err());
    assert!(check_span(mask, 10., mask as f64 * 10.).is_ok());
    assert!(validate_stamps(&[[0, 1], [9, 0]], mask).is_err());
    assert!(validate_stamps(&[[mask, 1], [2, 1], [9, 1]], mask).is_ok());
    assert!(validate_stamps(&[[0, 1], [mask, 1], [0, 1]], mask).is_err());
}
