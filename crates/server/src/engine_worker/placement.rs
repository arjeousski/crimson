//! Admission policy. Only load, reload and --print-plan come here.
use super::{Options, failure};
use crate::worker::Failure;
use engine::budget::{Admission, Runtime, Snapshot};
use engine::decode::Decoder;
use engine::weights::{DeviceWeights, SpillOrder};
use gpu::{Gpu, Heap, HeapBudget};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};

mod limits;

pub type Report = Arc<Mutex<Value>>;

#[derive(Default)]
pub struct Placement {
    pub auto: bool,
    long: bool,
    fixed_hot: bool,
    committed: std::sync::OnceLock<usize>,
    pub cap: Option<u64>,
    keep: gpu::DeviceKeep,
    pub order: Option<SpillOrder>,
    pub report: Option<Report>,
}

pub(crate) fn configure(
    opt: &mut Options,
    arg: impl Fn(&str) -> Option<String>,
    flag: impl Fn(&str) -> bool,
) -> Result<(), String> {
    opt.placement.keep = limits::keep()?;
    let manual = arg("--host-expert-layers");
    // Admission (choose_serving) is the DEFAULT serving path: it auto-tunes the spill count to
    // the card's real VRAM (fork semantics, Suite 0 A/B parity). Upstream's limits module supplies
    // the env-configurable cap/keep; --host-expert-layers N opts out to the legacy fit-or-fail
    // gate; auto from manual.is_none() keeps them mutually exclusive.
    let auto = flag("--auto-host-experts") || manual.is_none();
    // Extended contexts always have to pass pre-upload placement, including
    // a default server with no explicit cap or expert placement options.
    opt.placement.long = opt.ctx > 262144;
    opt.placement.fixed_hot = flag("--kv-hot") || std::env::var_os("KV_HOT").is_some();
    opt.host_expert_layers = opt.placement.configure(
        auto,
        manual,
        limits::cap(arg("--vram-cap-mib"))?,
        arg("--spill-order"),
    )?;
    if flag("--heap-snapshot") && !flag("--print-plan")
        || flag("--print-plan") && flag("--print-config")
    {
        return Err("--heap-snapshot needs --print-plan, which excludes --print-config".into());
    }
    if opt.host_expert_layers > 0 {
        eprintln!(
            "crimson-server: experimental host experts in {} layers, expect slower inference",
            opt.host_expert_layers
        );
    }
    Ok(())
}

impl Placement {
    pub(crate) fn describe_config(&self, config: &mut Value) {
        config["device_keep_bytes"] = json!(self.keep.bytes());
        if self.enabled() {
            config["auto_host_experts"] = serde_json::json!(self.auto);
            config["vram_cap_bytes"] = serde_json::json!(self.cap);
            if self.auto {
                config["host_expert_layers"] = serde_json::Value::Null;
            }
        }
    }

    pub fn enabled(&self) -> bool {
        self.long || self.auto || self.cap.is_some() || self.order.is_some()
    }
    pub fn configure(
        &mut self,
        auto: bool,
        manual: Option<String>,
        cap: Option<String>,
        order: Option<String>,
    ) -> Result<usize, String> {
        if auto && manual.is_some() {
            return Err(
                "use either --auto-host-experts or --host-expert-layers, including zero".into(),
            );
        }
        let count = manual
            .as_deref()
            .unwrap_or("0")
            .parse()
            .ok()
            .filter(|&n| n <= engine::decode::N_LAYER)
            .ok_or("--host-expert-layers: 0 to 40")?;
        self.auto = auto;
        self.cap = cap
            .map(|s| {
                s.parse::<u64>()
                    .ok()
                    .and_then(|n| n.checked_mul(1 << 20))
                    .filter(|&v| v > 0)
                    .ok_or("--vram-cap-mib: positive MiB, must fit in u64 bytes")
            })
            .transpose()?;
        self.order = order.as_deref().map(SpillOrder::parse).transpose()?;
        if self.enabled() {
            self.report = Some(Default::default());
        }
        Ok(count)
    }
}

fn read_snapshot(path: &str, cap: Option<u64>) -> Result<(String, Snapshot), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let v: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    if v.get("version").is_some_and(|version| version != 1) {
        return Err("unsupported heap snapshot version".into());
    }
    let num = |field: &Value, k: &str| {
        field[k]
            .as_u64()
            .ok_or_else(|| format!("snapshot requires unsigned {k}"))
    };
    let mut indices = [0; 3];
    let mut raw = [HeapBudget {
        size: 0,
        budget: 0,
        usage: 0,
    }; 3];
    for (i, key) in ["device", "bar", "host"].iter().enumerate() {
        let h = &v[*key];
        indices[i] = u32::try_from(num(h, "index")?).map_err(|_| "invalid heap index")?;
        raw[i] = HeapBudget {
            size: num(h, "size")?,
            budget: num(h, "budget")?,
            usage: num(h, "usage")?,
        };
    }
    Ok((
        v["name"].as_str().ok_or("snapshot requires name")?.into(),
        Snapshot {
            indices,
            raw,
            ram: num(&v, "ram")?,
            cap,
        },
    ))
}

fn describe(name: &str, s: &Snapshot) -> Value {
    let heap = |i: usize| {
        let b = s.raw[i];
        let e = s.effective(i);
        json!({"index":s.indices[i],"size":b.size,"budget":b.budget,"usage":b.usage,
            "effective_budget":e.budget,"free":e.free()})
    };
    json!({"version":1,"name":name,"device":heap(0),"bar":heap(1),"host":heap(2),
           "ram":s.ram,"cap_bytes":s.cap})
}

fn runtime(
    w: &model::Weights,
    opt: &Options,
    special: &[u32],
    chunk: u32,
) -> Result<Runtime, String> {
    let shortlist = if opt.depth.drafts() > 0 && opt.shortlist > 0 {
        let ids = engine::spec::shortlist_ids(special, opt.shortlist);
        let ring = engine::spec::SHORTLIST_RING;
        Decoder::shortlist_static_len(&ids, ring).map_err(|e| e.to_string())? as u64
            + u64::from(ring)
    } else {
        0
    };
    let vision = if let Some(v) = &opt.vision {
        let m = model::gguf::Model::open(&v.mmproj).map_err(|e| e.to_string())?;
        let cfg = vision::Config::from_gguf(&m).map_err(|e| e.to_string())?;
        Some(engine::vit::stream_buffers(&m, &cfg, v.max_tokens))
    } else {
        None
    };
    // Admission must reserve the MoE pool target and fixed buffers, not just
    // decoder+prefill: feed the fork's tuned partition in as the reserve floor so
    // choose_serving spills enough to leave the pool its bytes (mirrors the
    // pre-merge server reserve = max(user floor, Budgets::total)).
    let budgets = engine::budget::Budgets::compute(
        opt.ctx,
        opt.hot,
        opt.kv_q8,
        Decoder::prefill_plan_bytes(opt.ctx),
        opt.seqs,
        engine::budget::moe_target_mib(),
    );
    Ok(Runtime {
        ctx: opt.ctx,
        hot: opt.hot,
        q8: opt.kv_q8,
        seqs: opt.seqs,
        chunk,
        shortlist,
        row: w.output.ty().row_bytes(2048),
        ple: w.ngram.mapped_bytes,
        reserve: opt.reserve.max(budgets.total()),
        cache_limit: opt.host_cache_budget,
        park: if opt.park == 0 { 0 } else { opt.park_budget },
        vision,
    })
}

mod select;
use select::{describe_cost, select};

pub fn print(
    w: &model::Weights,
    opt: &Options,
    special: &[u32],
    file: Option<String>,
) -> Result<(), String> {
    let (name, s) = if let Some(path) = file {
        read_snapshot(&path, opt.placement.cap)?
    } else {
        let g = Gpu::new().map_err(|e| e.to_string())?;
        (g.name.clone(), Snapshot::read(&g, opt.placement.cap)?)
    };
    let (result, mut report) = select(w, opt, special, &name, &s);
    report["placement_order"] = json!(
        opt.placement
            .order
            .clone()
            .unwrap_or_else(engine::weights::tuned_spill_order)
            .layers(40)
    );
    println!("{report}");
    result.map(|_| ())
}

pub(super) struct Setup {
    pub hot: u32,
    pub chunk: Option<u32>,
    pub batch: Option<u32>,
    pub cache: Option<u64>,
    pub park: u64,
    plan: Option<(usize, Value)>,
}

impl Setup {
    /// A failed decoder, shortlist, prefill or tower must not pin the next attempt.
    pub fn commit(self, placement: &Placement) {
        if let Some((count, report)) = self.plan {
            if placement.auto {
                let _ = placement.committed.set(count);
            }
            if let Some(slot) = &placement.report {
                *slot.lock().unwrap() = report;
            }
        }
    }
}

pub(super) fn load(
    g: &mut Gpu,
    w: &model::Weights,
    opt: &Options,
    special: &[u32],
    cancelled: &dyn Fn() -> bool,
) -> Result<(DeviceWeights, Setup), Failure> {
    g.set_device_keep(opt.placement.keep);
    if !opt.placement.enabled() {
        let reserves = limits::reserves(g, w, opt, special)?;
        let (dw, _) = engine::weights::load_reserved(
            g,
            &w.model,
            reserves,
            opt.host_expert_layers,
            opt.depth.drafts() > 0,
            cancelled,
        )
        .map_err(failure)?;
        return Ok((
            dw,
            Setup {
                hot: opt.hot,
                chunk: None,
                batch: None,
                cache: opt.host_cache_budget,
                park: opt.park_budget,
                plan: None,
            },
        ));
    }
    let snapshot = || Snapshot::read(g, opt.placement.cap).map_err(Failure::Unavailable);
    let s = snapshot()?;
    let (result, mut report) = select(w, opt, special, &g.name, &s);
    let a = result.map_err(|e| {
        eprintln!("engine: placement {report}");
        Failure::Unavailable(e)
    })?;
    let now = snapshot()?;
    if now.indices != s.indices {
        return Err(Failure::Unavailable("heap layout changed".into()));
    }
    let a = a.recheck(&now).map_err(Failure::Unavailable)?;
    let park = if opt.park == 0 { 0 } else { opt.park_budget };
    describe_cost(&mut report, &a, &now, park, opt.host_cache_budget);
    report["snapshot"] = describe(&g.name, &now);
    eprintln!("engine: placement {report}");
    g.enable_placement_checks(opt.placement.cap);
    let setup = Setup {
        hot: report["hot"].as_u64().unwrap() as u32,
        batch: Some(report["batch"].as_u64().unwrap() as u32),
        chunk: Some(report["chunk"].as_u64().unwrap() as u32),
        park: a.cost.park_target,
        cache: Some(a.cost.host_kv + a.cost.checkpoints + a.cost.park_target),
        plan: Some((a.layers.len(), report)),
    };
    let (dw, r) = a
        .upload_cancellable(g, &w.model, cancelled)
        .map_err(failure)?;
    eprintln!(
        "engine: placed {} tensors device={} bar={} host={}",
        r.tensors, r.device_bytes, r.bar_bytes, r.host_bytes
    );
    Ok((dw, setup))
}

#[cfg(test)]
mod tests;
