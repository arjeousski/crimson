//! The thread that owns the GPU: loads the model for the first request, serves the jobs on one decoder
//! and one [`Session`] (prefix reuse, checkpoints, parked sequences) — one at a time, or two side by
//! side with `--seqs 2` (`jobs.rs`) — and frees the card after `idle` without a request.
//!
//! After a GPU error the thread unloads and refuses every later request: a lost device usually means
//! an amdgpu reset, and the workload must not be repeated blindly from a desktop session.

use crate::tower::Tower;
use crate::worker::{Command, Failure, GenStats};
use engine::decode::Decoder;
use engine::spec::{self, Session};
use gpu::Gpu;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::time::Instant;

pub mod cardfit;
mod marks;
mod options;
pub mod placement;
pub use options::Options;
mod held;
mod jobs;
mod request;
pub mod resources;
mod run;
pub(crate) mod snapshot;
mod uma;

fn failure(e: gpu::Error) -> Failure {
    match e {
        gpu::Error::Cancelled => Failure::Unavailable(e.to_string()),
        gpu::Error::OutOfBudget { .. } => Failure::Unavailable(format!("cannot load: {e}")),
        e => Failure::Internal(e.to_string()),
    }
}

/// Also clear the health flag if the worker unwinds during generation.
struct Unload<'a>(&'a AtomicBool);

impl Drop for Unload<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Covers unexpected thread exit, including a panic outside a loaded session.
struct WorkerLifetime(Arc<AtomicBool>);

impl Drop for WorkerLifetime {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Serves `rx` until every sender is gone. `eog` = the end-of-generation tokens, `special` = the
/// control tokens for the draft shortlist, `loaded` mirrors whether the model sits in VRAM.
pub fn run(
    rx: Receiver<Command>,
    w: Arc<model::Weights>,
    eog: Vec<u32>,
    special: Vec<u32>,
    opt: Options,
    loaded: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
) {
    let mut weights = w;
    run_loop(&rx, opt.preload, stopped, |next| {
        let _unload = Unload(&loaded);
        let result = serve(&rx, next, &weights, &eog, &special, &opt, &loaded);
        if matches!(&result,Err(Failure::Unavailable(reason)) if reason.starts_with("cannot load:"))
        {
            opt.load_refused.store(true, Ordering::Release);
        }
        #[cfg(target_os = "linux")]
        if let Some(w) = Arc::get_mut(&mut weights)
            && let Err(e) = w.model.discard_resident_pages()
        {
            eprintln!("engine: cannot discard mapped pages: {e}");
        }
        result
    });
}

fn run_loop(
    rx: &Receiver<Command>,
    preload: bool,
    stopped: Arc<AtomicBool>,
    mut serve: impl FnMut(&mut Option<Command>) -> Result<(), Failure>,
) {
    let lifetime = WorkerLifetime(stopped);
    let mut broken: Option<String> = None;
    let mut attempt = |mut next| {
        let result = serve(&mut next);
        if matches!(result, Err(Failure::Internal(_))) {
            lifetime.0.store(true, Ordering::Release);
        }
        // Even a preloaded worker can hold a queued job behind a running
        // generation when that generation fails. Preserve the actual error.
        match (next, &result) {
            (Some(Command::Gen(j)), Err(e)) => j.sink.finish(Err(e.clone())),
            // The session has dropped its GPU resources and the health flag is clear.
            (Some(unload @ Command::Unload { .. }), Ok(())) => unload.unloaded(),
            _ => {}
        }
        result
    };
    if preload {
        // serves until the senders are gone or the card is freed (`idle`); later loads are lazy
        match attempt(None) {
            Ok(()) => {}
            Err(Failure::Internal(m)) => {
                eprintln!("engine: {m}");
                broken = Some(m);
            }
            // the card is busy or short of memory: the first request tries again and answers 503
            Err(e) => eprintln!("engine: preload: {e:?}"),
        }
    }
    while let Ok(cmd) = rx.recv() {
        let job = match cmd {
            // the card is already free — an unload landed between sessions
            unload @ Command::Unload { .. } => {
                if broken.is_none() {
                    unload.unloaded();
                }
                continue;
            }
            #[cfg(feature = "probe4")]
            Command::Probe4(job) => {
                job.finish(Err(Failure::Unavailable("no resident worker".into())));
                continue;
            }
            Command::Gen(job) => job,
        };
        if let Some(why) = &broken {
            job.sink.finish(Err(Failure::Unavailable(format!(
                "the engine stopped after a GPU error ({why}); check the kernel log and restart the server"
            ))));
            continue;
        }
        if job.cancel.load(Ordering::Relaxed) {
            job.sink.finish(Ok(GenStats::default()));
            continue;
        }
        if let Err(e) = attempt(Some(Command::Gen(job))) {
            eprintln!("engine: {e:?}");
            if let Failure::Internal(m) = e {
                broken = Some(m);
            }
        }
    }
}

/// Loads, serves `next` and what follows, unloads. `Err` = a failure of the job still in `next`
/// (loading) — failures of a generation are reported to their job and returned as well.
fn serve(
    rx: &Receiver<Command>,
    next: &mut Option<Command>,
    w: &Arc<model::Weights>,
    eog: &[u32],
    special: &[u32],
    opt: &Options,
    loaded: &AtomicBool,
) -> Result<(), Failure> {
    let t_load = Instant::now();
    let mut g = Gpu::new().map_err(failure)?;
    let used = g.vram_counter();
    let before = used();
    let result = session(&mut g, rx, next, w, eog, special, opt, loaded, t_load);
    // Expire handles only after an actual load. A first lazy load keeps
    // the epoch advertised before admission.
    if loaded.swap(false, Ordering::AcqRel) {
        opt.worker_epoch.fetch_add(1, Ordering::Release);
    }
    let remaining =
        [gpu::Heap::Device, gpu::Heap::Bar, gpu::Heap::Host].map(|heap| g.held(heap).bytes);
    drop(g);
    finish(result, remaining, before, used)
}

#[allow(clippy::too_many_arguments)]
fn session(
    g: &mut Gpu,
    rx: &Receiver<Command>,
    next: &mut Option<Command>,
    w: &Arc<model::Weights>,
    eog: &[u32],
    special: &[u32],
    opt: &Options,
    loaded: &AtomicBool,
    t_load: Instant,
) -> Result<(), Failure> {
    let (dw, setup) = placement::load(g, w, opt, special, &|| {
        opt.shutdown.load(Ordering::Acquire)
            || matches!(next.as_ref(), Some(Command::Gen(j)) if j.cancel.load(Ordering::Relaxed))
    })?;
    let mut dec = match Decoder::with_seqs(
        g,
        &dw,
        opt.ctx,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        opt.kv_q8,
        setup.hot,
        opt.vision.is_some(),
        opt.seqs,
    ) {
        Ok(d) => d,
        Err(e) => {
            dw.free(g);
            return Err(failure(e));
        }
    };
    // Everything the decoder ever allocates on the device is allocated here, under the budget check:
    // the prefill scratch too, which otherwise comes with the first long prompt.
    let mut result = dec.set_host_cache_budget(setup.cache).map_err(failure);
    if result.is_ok() && opt.depth.drafts() > 0 && opt.shortlist > 0 {
        let ids = spec::shortlist_ids(special, opt.shortlist);
        result = dec
            .set_shortlist(&ids, spec::SHORTLIST_RING)
            .map_err(failure);
    }
    let bulk = result.is_ok() && !gpu::window_prefill();
    let private = if opt.side_enabled() {
        dec.side_headroom()
    } else {
        0
    };
    let _chunk = bulk.then(|| dec.select_with_batch(setup.chunk, setup.batch, private));
    if bulk {
        result = dec.prefill_alloc().map_err(failure);
    }
    if result.is_ok() && std::env::var("CRIMSON_W12").as_deref() == Ok("1") {
        // Never expand a fixed admission plan after it has passed.
        if bulk && !opt.placement.enabled() && opt.depth.drafts() > 0 && opt.suffix.is_some() {
            result = dec.try_wide_verify(private).map_err(failure);
        }
        eprintln!("engine: solo verify width {}", dec.verify_cols());
    }
    if result.is_ok()
        && bulk
        && !opt.side_enabled()
        && opt.vision.is_none()
        && opt.depth.drafts() == 2
    {
        result = dec.configure_expert_replica(&dw).map_err(failure);
    }
    // the tower's scratch is the prefill scratch: after it exists
    let mut tower: Option<Tower> = None;
    if let (Ok(()), Some(v)) = (&result, &opt.vision) {
        match Tower::load(g, &dec, v) {
            Ok(t) => tower = Some(t),
            Err(e) => result = Err(e),
        }
    }
    let mut sess = Session::for_decoder(&dec);
    sess.set_park_budget(setup.park);
    // XT81: checkpoints retained per parked entry (fork), on top of the placement setup.
    sess.set_park_ckpt_keep(opt.park_ckpt_keep);
    let park = if setup.park == 0 { 0 } else { opt.park };
    let mut load_s = t_load.elapsed().as_secs_f64();
    let waited = next.is_some();
    // TODO B6: a log that cannot be opened is reported, not fatal
    let mut round_log = opt.round_log.as_deref().and_then(crate::rounds::open);
    // While the model sits in VRAM the n-gram table stays in RAM: a row that memory pressure evicted
    // costs 0.4–1.0 ms per token (TODO L7). On its own thread: a cold table is 11.5 GB of reads.
    let mut pin = None;
    if result.is_ok() {
        if bulk {
            opt.chunk.store(engine::decode::pf_max(), Ordering::Relaxed);
            opt.batch
                .store(engine::decode::pf_batch(), Ordering::Relaxed);
        }
        #[cfg(feature = "transfer-profile")]
        g.report_transfers("load");
        setup.commit(&opt.placement);
        opt.load_refused.store(false, Ordering::Release);
        let memory = dec.memory_report(&dw);
        *opt.resources.lock().unwrap() = Some(resources::Resources::from_load(
            g,
            &memory,
            private,
            dec.verify_cols(),
        ));
        loaded.store(true, Ordering::Release);
        eprintln!("engine: model loaded in {load_s:.2} s");
        if !waited {
            // loaded at start (`preload`): no request's `load_ms`
            load_s = 0.0;
        }
        let n_ring = dec.moe_cache_info().map_or(0, |x| x.3);
        let gdn_mode = if std::env::var_os("PF_GDN_WMMA").is_some_and(|v| v == "1") {
            "wmma"
        } else {
            "delta"
        };
        // Fork diagnostic (XT58): the KV hot ring and slot count this load sized for.
        let hot = opt.hot;
        let slots = if opt.hot < opt.ctx {
            engine::attn::seq_slots(opt.ctx, opt.hot, opt.seqs)
        } else {
            0
        };
        eprintln!(
            "engine: ctx {} | kv {} (hot {}, slots {}) | prefill ring {} | gdn {}",
            opt.ctx,
            if opt.kv_q8 { "q8" } else { "f16" },
            hot,
            slots,
            n_ring,
            gdn_mode,
        );
        // TODO B9: what the load allocated, per buffer class and heap, against the heap budgets
        for l in memory.lines() {
            eprintln!("engine: {l}");
        }
        let w = w.clone();
        pin = Some(std::thread::spawn(move || {
            let t = Instant::now();
            let bytes = w.model.files[w.ple_table.t.shard].mmap.len() as u64;
            if gpu::available_ram().is_some_and(|free| free < bytes.saturating_add(1 << 30)) {
                eprintln!(
                    "engine: n-gram table not locked (insufficient available RAM for the shard and 1 GiB reserve)"
                );
                return false;
            }
            let r = w.model.lock(&w.ple_table.t);
            match &r {
                Ok(()) => eprintln!(
                    "engine: n-gram table locked in RAM after {:.1} s",
                    t.elapsed().as_secs_f64()
                ),
                Err(e) => eprintln!(
                    "engine: n-gram table not locked ({e}); raise LimitMEMLOCK for this service"
                ),
            }
            r.is_ok()
        }));
    }
    if result.is_ok() {
        let mut shop = run::Shop {
            g,
            w,
            eog,
            opt,
            park,
            dec: &mut dec,
            sess: &mut sess,
            tower: &mut tower,
            round_log: &mut round_log,
            load_s,
            promoted_last: [0; 2],
        };
        result = jobs::serve_jobs(&mut shop, rx, next, opt.idle);
    }
    sess.destroy(&mut dec);
    if let Some(t) = tower {
        t.destroy(g);
    }
    dec.destroy();
    dw.free(g);
    if pin.is_some_and(|h| h.join().unwrap_or(false)) {
        let _ = w.model.unlock(&w.ple_table.t);
    }
    result
}

fn finish(
    result: Result<(), Failure>,
    remaining: [u64; 3],
    before: Option<u64>,
    used: impl Fn() -> Option<u64>,
) -> Result<(), Failure> {
    // Preserve a terminal device failure, including when teardown also fails.
    if matches!(result, Err(Failure::Internal(_))) {
        return result;
    }
    if remaining != [0; 3] {
        return Err(Failure::Internal(format!(
            "unreleased GPU buffers {remaining:?}"
        )));
    }
    // A successful driver teardown can precede the kernel's budget update.
    // Wait only on a large change, never indefinitely on other applications.
    let start = Instant::now();
    if let Some(before) = before {
        while used().is_some_and(|bytes| bytes > before.saturating_add(256 << 20)) {
            if start.elapsed() >= std::time::Duration::from_secs(2) {
                return Err(Failure::Unavailable(
                    "GPU memory still busy after teardown".into(),
                ));
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    eprintln!(
        "engine: released all tracked buffers; budget wait {} ms",
        start.elapsed().as_millis()
    );
    result
}

#[cfg(test)]
mod tests;
