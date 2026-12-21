//! CLI policy is resolved before the worker owns any resources.
use super::*;
use engine_worker::Options;

pub(super) struct Flags<'a>(pub &'a [String]);

pub(super) struct Spec {
    pub n: usize,
    pub shortlist: String,
    auto: bool,
}

impl Flags<'_> {
    pub fn arg(&self, k: &str) -> Option<String> {
        args::options(self.0)
            .find(|(key, _)| *key == k)?
            .1
            .map(String::from)
    }
    pub fn flag(&self, k: &str) -> bool {
        args::options(self.0).any(|(key, _)| key == k)
    }
    fn parsed(&self, k: &str, d: &str) -> String {
        self.arg(k).unwrap_or_else(|| d.to_string())
    }
    pub fn address(&self) -> String {
        let addr = args::address(
            &self.parsed("--host", "127.0.0.1"),
            &self.parsed("--port", "8090"),
        );
        if self.flag("--offline")
            && !addr
                .parse::<std::net::SocketAddr>()
                .is_ok_and(|a| a.ip().is_loopback())
        {
            die("--offline requires a numeric loopback listener".into());
        }
        addr
    }
    pub fn cache(&self, opt: &mut Options) -> u32 {
        if let Some(value) = self.arg("--ctx") {
            opt.ctx = value
                .parse()
                .unwrap_or_else(|_| die(format!("--ctx {value}: expected a token count")));
        }
        let kv = self.arg("--kv");
        opt.kv_q8 = args::kv_format(opt.ctx, kv.as_deref()).unwrap_or_else(|e| die(e));
        // TODO MA2: resident sequences share the card memory of one context
        if let Some(value) = self.arg("--seqs") {
            opt.seqs = value
                .parse()
                .ok()
                .filter(|n| matches!(n, 1 | 2))
                .unwrap_or_else(|| die(format!("--seqs {value}: 1 or 2")));
        }
        let ctx_class = opt.ctx;
        let confirm = self.arg("--confirm-context");
        if let Some(value) = &confirm
            && (!matches!(ctx_class, 786432 | 1048576) || value.parse::<u32>() != Ok(ctx_class))
        {
            die("--confirm-context must match --ctx 786432 or 1048576".into());
        }
        args::check_context(
            ctx_class,
            opt.kv_q8,
            opt.seqs,
            self.flag("--experimental-context"),
            self.flag("--print-plan") || confirm.is_some(),
        )
        .unwrap_or_else(|e| die(e));
        if ctx_class > 262144
            && let Ok(v) = std::env::var("KV_HOT")
        {
            args::kv_hot(ctx_class, &v).unwrap_or_else(|e| die(format!("KV_HOT: {e}")));
        }
        args::check_ring(ctx_class, opt.kv_q8, self.flag("--kv-hot")).unwrap_or_else(|e| die(e));
        if let Some(value) = self.arg("--kv-hot") {
            if std::env::var_os("KV_HOT").is_some() {
                die("use either --kv-hot or KV_HOT".into());
            }
            opt.hot = args::kv_hot(ctx_class, &value).unwrap_or_else(|e| die(e));
        } else {
            (opt.ctx, opt.hot) = engine::decode::seq_room(ctx_class, opt.kv_q8, opt.seqs);
            if opt.hot == 0 {
                die("no room for a valid KV ring".into());
            }
        }
        eprintln!(
            "crimson-server: --ctx {ctx_class}, KV {} ({}), {} sequence(s), {} tokens each, {} on GPU per sequence",
            if opt.kv_q8 { "q8" } else { "f16" },
            if kv.is_some() { "explicit" } else { "auto" },
            opt.seqs,
            opt.ctx,
            opt.hot
        );
        ctx_class
    }
    pub fn speculation(&self, opt: &mut Options) -> Spec {
        let n = self.arg("--spec").map_or(opt.depth.drafts(), |value| {
            value
                .parse()
                .ok()
                .filter(|&d| d <= 3)
                .unwrap_or_else(|| die("--spec: 0 to 3".into()))
        });
        settings::conflicts(|k| self.flag(k));
        let margins = if self.flag("--no-margins") {
            None
        } else if let Some(m) = self.arg("--margins") {
            Some(settings::margins("--margins", &m, n).unwrap_or_else(|e| die(e)))
        } else {
            opt.depth.margins()
        };
        opt.depth = engine::spec::Depth::from_parts(n, margins.as_deref());
        // Resolve the automatic suffix policy once the tokenizer is ready.
        let suffix_arg = if self.flag("--no-suffix") {
            None
        } else {
            Some(self.arg("--suffix").unwrap_or_else(|| "auto".into()))
        };
        if let Some(k) = suffix_arg.as_deref().filter(|&k| k != "auto") {
            let k = k
                .parse()
                .ok()
                .filter(|&k| k >= engine::spec::suffix::KMIN)
                .unwrap_or_else(|| {
                    die(format!(
                        "--suffix {k}: auto or a match length of at least 3"
                    ))
                });
            opt.suffix = Some(engine::spec::suffix::SuffixPolicy::uniform(k));
        }
        let shortlist = self.parsed("--shortlist", &opt.shortlist.to_string());
        opt.shortlist = engine::spec::parse_shortlist(&shortlist, opt.depth.drafts())
            .unwrap_or_else(|e| die(e));
        Spec {
            n,
            shortlist,
            auto: suffix_arg.as_deref() == Some("auto"),
        }
    }
    fn parking(&self, opt: &mut Options) {
        opt.idle = args::wait_seconds("--idle-unload", self.arg("--idle-unload"))
            .unwrap_or_else(|e| die(e));
        if let Some(n) = self.arg("--park") {
            opt.park = n
                .parse()
                .ok()
                .filter(|n| *n <= 64)
                .unwrap_or_else(|| die("--park: a number from 0 to 64".into()));
        }
        if let Some(gib) = self.arg("--park-budget") {
            opt.park_budget = gib
                .parse::<u64>()
                .ok()
                .filter(|g| (1..=1024).contains(g))
                .unwrap_or_else(|| die("--park-budget: GiB, 1 to 1024".into()))
                << 30;
        }
        if let Some(n) = self.arg("--park-ckpt-keep") {
            opt.park_ckpt_keep = n
                .parse()
                .ok()
                .filter(|n| (1..=64).contains(n))
                .unwrap_or_else(|| die("--park-ckpt-keep: a number from 1 to 64".into()));
        }
    }
    pub fn resources(&self, opt: &mut Options) -> u64 {
        self.parking(opt);
        let resident = engine::decode::resident_host_bytes(opt.ctx, opt.hot, opt.kv_q8, opt.seqs);
        opt.host_cache_budget = self
            .arg("--host-cache-budget")
            .map(|gib| args::host_cache_budget(&gib, resident).unwrap_or_else(|e| die(e)));
        opt.preload = self.flag("--preload");
        opt.round_log = self.arg("--round-log").map(std::path::PathBuf::from);
        opt.token_log =
            crate::rounds::token_log(self.arg("--test-token-log"), opt).unwrap_or_else(|e| die(e));
        let prefill = self
            .arg("--prefill")
            .or_else(|| std::env::var("PF_F16").ok())
            .unwrap_or_else(|| "f16".into());
        engine::decode::set_prefill_format(
            engine::decode::PrefillFormat::parse(&prefill)
                .unwrap_or_else(|| die(format!("--prefill {prefill}: f16, dense or split"))),
        );
        resident
    }
    pub fn images(&self, opt: &mut Options) -> Option<crate::api::VisionApi> {
        // image input (TODO V7): the tower's file, and the tokens per image (the llama.cpp route's setting)
        let tokens = |flag: &str| -> u32 {
            self.parsed(flag, "1024")
                .parse()
                .ok()
                .filter(|n| (vision::MIN_TOKENS..=vision::MAX_TOKENS).contains(n))
                .unwrap_or_else(|| die(format!("{flag}: a number from 8 to 4096")))
        };
        let (image_min, image_max) = (tokens("--image-min-tokens"), tokens("--image-max-tokens"));
        let image_strict_max = self.flag("--image-strict-max");
        if image_min > image_max {
            die("--image-min-tokens is above --image-max-tokens".into());
        }
        // The tower is built for the largest image whose scratch fits the prefill scratch it borrows: more
        // than --image-max-tokens, which an upscaled image can pass (see `VisionApi::cap`).
        let p = self.arg("--mmproj")?;
        if gpu::window_prefill() {
            die("AMD_ENGINE_NO_WMMA=1 supports text only".to_string())
        }
        let m = model::gguf::Model::open(&p).unwrap_or_else(|e| die(e.to_string()));
        let cfg = vision::Config::from_gguf(&m).unwrap_or_else(|e| die(e.to_string()));
        // Validate against the smaller guaranteed plan before the GPU is opened.
        let chunk = engine::decode::Decoder::prefill_chunk().unwrap_or(1024);
        let room = engine::decode::Decoder::prefill_plan_for_ring(opt.ctx, opt.hot, chunk).bytes();
        let fits = |t: u32| engine::vit::work_bytes(&m, &cfg, t, engine::vit::Home::Stream) <= room;
        let image_cap = (1..=vision::MAX_TOKENS / 64)
            .rev()
            .map(|k| 64 * k)
            .find(|&t| fits(t))
            .unwrap_or(0);
        if image_cap < image_max {
            die(format!(
                "--image-max-tokens {image_max}: the prefill scratch ({} MiB) has room for images of {image_cap} tokens",
                room >> 20
            ));
        }
        opt.vision = Some(crate::tower::VisionOptions {
            mmproj: p.into(),
            max_tokens: image_cap,
            reserve: self
                .parsed("--vision-reserve", "256")
                .parse::<u64>()
                .ok()
                .filter(|&mib| mib <= 1 << 20)
                .unwrap_or_else(|| die("--vision-reserve: MiB".into()))
                << 20,
        });
        Some(crate::api::VisionApi {
            cfg,
            min_tokens: image_min,
            max_tokens: image_max,
            strict_max: image_strict_max,
            cap: image_cap,
        })
    }
    pub fn tokenizer(&self, opt: &mut Options, app: &mut App, spec: &Spec) {
        let n = spec.n;
        if spec.auto {
            let id = |s: &str| {
                app.tok
                    .token_id(s)
                    .unwrap_or_else(|| die(format!("no token {s}")))
            };
            opt.suffix = Some(engine::spec::suffix::SuffixPolicy::auto([
                id("<think>"),
                id("</think>"),
                id("<tool_call>"),
                id("</tool_call>"),
            ]));
        }
        if self.flag("--no-call-margins") {
            if let Some(p) = opt.suffix.as_mut() {
                p.call_depth = None;
            }
        } else if let Some(m) = self.arg("--call-margins") {
            let Some(p) = opt.suffix.as_mut().filter(|p| p.marks.is_some() && n > 0) else {
                die("--call-margins needs --suffix auto and --spec above zero".into());
            };
            let v = settings::margins("--call-margins", &m, 3).unwrap_or_else(|e| die(e));
            p.call_depth = Some(engine::spec::Depth::Margins3(v.try_into().unwrap()));
        }
        app.chunk = opt.chunk.clone();
        app.batch = opt.batch.clone();
        app.resources = opt.resources.clone();
        app.worker_epoch = opt.worker_epoch.clone();
        app.load_refused = opt.load_refused.clone();
        if n == 0 {
            opt.suffix = None;
        }
    }
    pub fn sampling(&self, app: &mut App) {
        if let Some(name) = self.arg("--alias") {
            app.model_id = name;
        }
        let number = |k: &str| {
            self.arg(k).map(|v| {
                v.parse::<f32>()
                    .ok()
                    .filter(|x| x.is_finite())
                    .unwrap_or_else(|| die(format!("{k} {v}: a number")))
            })
        };
        app.defaults = crate::api::SamplingOverrides {
            temp: number("--temp"),
            top_p: number("--top-p"),
            top_k: self.arg("--top-k").map(|v| {
                v.parse()
                    .unwrap_or_else(|_| die(format!("--top-k {v}: a whole number")))
            }),
            present: number("--presence-penalty"),
        };
        app.reasoning_budget =
            args::budget(self.arg("--reasoning-budget")).unwrap_or_else(|e| die(e));
        app.unload_timeout = args::wait_seconds("--unload-timeout", self.arg("--unload-timeout"))
            .unwrap_or_else(|e| die(e));
        app.no_tools_note = self.flag("--no-tools-note");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn profile_override_is_local() {
        let mut opt = Options::serving();
        let original = opt.park;
        let test = (original + 1) % 65;
        let args = ["--park".into(), test.to_string()];
        Flags(&args).parking(&mut opt);
        assert_eq!(opt.park, test);
        assert_eq!(Options::serving().park, original);
    }

    #[test]
    fn park_ckpt_keep_override_is_local() {
        let mut opt = Options::serving();
        assert_eq!(opt.park_ckpt_keep, 8);
        let args = ["--park-ckpt-keep".into(), "12".into()];
        Flags(&args).parking(&mut opt);
        assert_eq!(opt.park_ckpt_keep, 12);
        assert_eq!(Options::serving().park_ckpt_keep, 8);
    }
}
