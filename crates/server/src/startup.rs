mod options;
use options::Flags;
mod report;
use std::sync::atomic::Ordering;
mod settings;
use crate::{args, profile};

use crate::api::{App, router};
use crate::engine_worker;
use std::sync::{Arc, atomic::AtomicBool};

pub fn die(msg: String) -> ! {
    eprintln!("crimson-server: {msg}");
    std::process::exit(2)
}

/// Shared CLI bootstrap. As in the standalone server, invalid options
/// terminate the command. No listener is created here.
pub fn start(a: Vec<String>) -> Option<(String, axum::Router, std::thread::JoinHandle<()>)> {
    start_native(a, None)
}

/// The optional directory comes from the leased local session, never a request.
pub fn start_native(
    a: Vec<String>,
    checkpoint: Option<(std::path::PathBuf, std::fs::File)>,
) -> Option<(String, axum::Router, std::thread::JoinHandle<()>)> {
    start_interruptible(a, checkpoint, Arc::default())
}

fn serving(a: &[String]) -> bool {
    match args::check(a).unwrap_or_else(|e| die(e)) {
        args::Early::Help => {
            print!("{}", args::USAGE);
            return false;
        }
        args::Early::Version => {
            println!("crimson-server {}", env!("ENGINE_VERSION"));
            return false;
        }
        args::Early::ListDevices => {
            let all = gpu::devices().unwrap_or_else(|e| die(e.to_string()));
            all.iter().for_each(|d| println!("{d}"));
            return false;
        }
        args::Early::Serve => {}
    }

    true
}
pub fn start_interruptible(
    a: Vec<String>,
    checkpoint: Option<(std::path::PathBuf, std::fs::File)>,
    shutdown: Arc<AtomicBool>,
) -> Option<(String, axum::Router, std::thread::JoinHandle<()>)> {
    let (addr, app, worker) = start_app(a, checkpoint, shutdown)?;
    Some((addr, router(app), worker))
}

#[cfg(feature = "probe4")]
pub fn start_probe_lab(a: Vec<String>) -> Option<(Arc<App>, std::thread::JoinHandle<()>)> {
    let (_, mut app, worker) = start_app(a, None, Arc::default())?;
    if app.private_scores() {
        let config = &mut Arc::get_mut(&mut app)?.config;
        for cap in ["private_group", "raw_pair"] {
            config["capabilities"][cap] = serde_json::json!(true);
        }
    }
    Some((app, worker))
}

fn start_app(
    a: Vec<String>,
    checkpoint: Option<(std::path::PathBuf, std::fs::File)>,
    shutdown: Arc<AtomicBool>,
) -> Option<(String, Arc<App>, std::thread::JoinHandle<()>)> {
    if !serving(&a) || shutdown.load(Ordering::Acquire) {
        return None;
    }
    args::check_prefill_chunk().unwrap_or_else(|e| die(e));
    let flags = Flags(&a);
    let arg = |k: &str| flags.arg(k);
    let flag = |k: &str| flags.flag(k);
    let addr = flags.address();
    let (w, mut opt, mtp) = profile::select(
        arg("--model"),
        arg("--ngram"),
        arg("--spec").and_then(|v| v.parse::<usize>().ok()) != Some(0),
    )
    .unwrap_or_else(|e| die(e));
    if let Some(d) = arg("--device") {
        gpu::select_device(&d);
    }
    // XT55: --vram-cap-mib pre-caps the raw heap budgets in gpu::memory so every sizing
    // consumer reproduces a smaller card. Admission's own cap (placement) stays idempotent
    // on top of it, so the two coexist.
    if let Some(cap) = arg("--vram-cap-mib") {
        match cap.parse::<u64>() {
            Ok(n) if n > 0 => gpu::set_vram_cap(n),
            _ => die(format!("--vram-cap-mib {cap}: MiB of VRAM to simulate")),
        }
    }
    let ctx_class = flags.cache(&mut opt);
    if ctx_class > 262144 && ctx_class as usize > w.cfg.context_train {
        die(format!(
            "--ctx {ctx_class} exceeds the model's trained context of {}",
            w.cfg.context_train
        ));
    }
    engine_worker::placement::configure(&mut opt, arg, flag).unwrap_or_else(|e| die(e));
    let spec = flags.speculation(&mut opt);
    opt.shutdown = shutdown.clone();
    let resident = flags.resources(&mut opt);
    // Fork P2.0b: CARDFIT=1 fills geometry gaps (hot, park, host-cache budgets) from card
    // identity; explicit CLI flags win. Placed after `resources` so its host_cache_budget
    // survives — resources defaults that field to None when --host-cache-budget is absent.
    if std::env::var("CARDFIT").as_deref() == Ok("1") {
        let dev_sel = arg("--device");
        engine_worker::cardfit::apply(&mut opt, &w, dev_sel.as_deref(), |k| arg(k).is_some())
            .unwrap_or_else(|e| die(e));
    }
    if shutdown.load(Ordering::Acquire) {
        return None;
    }
    let vision = flags.images(&mut opt);
    if shutdown.load(Ordering::Acquire) {
        return None;
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let loaded = Arc::new(AtomicBool::new(false));
    let mut app =
        App::new(&w.model, opt.ctx as usize, tx, loaded.clone()).unwrap_or_else(|e| die(e));
    flags.tokenizer(&mut opt, &mut app, &spec);
    flags.sampling(&mut app);
    let (n, shortlist) = (spec.n, spec.shortlist);
    app.vision = vision;
    let special = app.tok.special_ids();
    if flag("--print-plan") {
        engine_worker::placement::print(&w, &opt, &special, arg("--heap-snapshot"))
            .unwrap_or_else(|e| die(e));
        return None;
    }
    app.placement = opt.placement.report.clone();
    let effective = if opt.shortlist == 0 {
        0
    } else {
        engine::decode::Decoder::shortlist_static_len(
            &engine::spec::shortlist_ids(&special, opt.shortlist),
            engine::spec::SHORTLIST_RING,
        )
        .unwrap_or_else(|e| die(format!("--shortlist {shortlist} failed validation. {e}")))
    };
    if effective != opt.shortlist {
        eprintln!("crimson-server: --shortlist {shortlist} uses {effective} static tokens");
    }
    let persist = checkpoint.is_some() && engine_worker::snapshot::supported(&opt);
    let report = report::Resolved {
        n,
        ctx_class,
        resident,
        effective,
        mtp,
    };
    if !report.configure(&flags, &addr, &w, &opt, &mut app) {
        return None;
    }
    if shutdown.load(Ordering::Acquire) {
        return None;
    }
    if let Some((dir, lease)) = checkpoint {
        if persist {
            match engine_worker::snapshot::Snapshot::new(dir, lease, &app.config, &w) {
                Ok(snapshot) => opt.snapshot = Some(snapshot),
                Err(e) => eprintln!("engine: cannot identify checkpoint build: {e}"),
            }
        }
        app.config["native_checkpoint"] = serde_json::json!(opt.snapshot.is_some());
    }
    if shutdown.load(Ordering::Acquire) {
        return None;
    }
    gpu::validate_device().unwrap_or_else(|e| die(e.to_string()));
    let stopped = app.stopped.clone();
    let eog = app.eog.clone();
    opt.turn_start = app.tok.token_id("<|im_start|>");
    opt.think_end = app.tok.token_id("</think>");
    opt.system_role = match app.tok.encode("system", false)[..] {
        [id] => Some(id),
        _ => None,
    };
    let worker = std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || engine_worker::run(rx, w, eog, special, opt, loaded, stopped))
        .unwrap_or_else(|e| die(format!("cannot start engine worker: {e}")));

    Some((addr, Arc::new(app), worker))
}

#[test]
fn cancelled_before_model_lookup() {
    assert!(
        start_interruptible(
            vec!["--model".into(), "missing".into()],
            None,
            Arc::new(AtomicBool::new(true))
        )
        .is_none()
    );
}
