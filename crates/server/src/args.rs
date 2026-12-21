//! The server's command line: usage text, `--help` / `--version`, and the check that every argument
//! is one the server knows. The values themselves are read in `main`.

pub const USAGE: &str = "\
crimson server: Qwen4-35B-A3B (UD-IQ4_XS) on a Radeon RX 7900 XTX behind an OpenAI-compatible endpoint

  crimson server [--model FILE|DIR] [--host 127.0.0.1] [--port 8090] [--ctx 131072] [--seqs 1] [--kv-hot N]
      [--device INDEX|NAME] [--host-expert-layers N] [--list-devices] [--print-config] [--ngram FILE] [--hash-weights]
      [--mmproj FILE [--image-min-tokens 1024] [--image-max-tokens 1024] [--image-strict-max] [--vision-reserve 256]]
      [--preload] [--idle-unload SECONDS] [--kv q8|f16] [--spec 2] [--margins 0.5,1[,m3] | --no-margins] [--call-margins 0.5,1,2 | --no-call-margins]
      [--suffix auto|K | --no-suffix] [--shortlist 40960] [--prefill f16|dense|split]
      [--round-log FILE] [--alias NAME] [--temp N] [--top-p N] [--top-k N] [--presence-penalty N]
      [--reasoning-budget N] [--no-tools-note] [--park 3] [--park-budget 4] [--park-ckpt-keep 8] [--host-cache-budget GIB]

Model and endpoint
  --model FILE|DIR     first shard or directory containing one compatible pair. Default:
                       AMD_ENGINE_MODEL, then ./models/, the checkout's models/,
                       ~/.local/share/amd-engine/,
                       then the original filename in ~/Downloads/
  --ngram FILE         replace the host table (IQ4_NL or experimental BF16). Requires both base shards.
  --hash-weights       compute SHA-256 of the selected weights at startup for benchmarks
  --print-config       print the selected model and settings as JSON and exit without using the GPU
  --host ADDR          address to listen on (127.0.0.1)
  --port N             port to listen on (8090)
  --ctx N              context in tokens: 65536, 98304, 131072 or 262144 (131072); 16384 and 32768
                       leave more VRAM to the desktop and have not been measured yet
  --experimental-context  allow 393216, 524288, 786432 or 1048576 with Q8 and one sequence.
  --confirm-context N  required for 786432 and 1048576 unless planning. Must match --ctx.
                       Validate 524288 before 786432 and 786432 before 1048576.
  --seqs N             conversations kept on the card side by side, 1 or 2 (1). With 2 a request
                       that continues either of them starts without a copy, and two requests are
                       served at once (a long answer and the request behind it share the card;
                       a third request waits). They share the card memory of one: at --ctx 262144
                       each keeps 262144 tokens with a smaller part of them on the card, below
                       that each has half of --ctx
  --device INDEX|NAME  the card to open, by its index in --list-devices or a part of its name.
                       Default: the RDNA3 Radeon card with the most VRAM. Any other card is
                       opened as asked and is unverified
  --vram-cap-mib MIB   override what the server sees as this card's total/available VRAM, set
                       to MIB MiB: load-time sizing (weights spill, pool) then uses that cap.
                       Default: the card's real size. Env fallback: AMD_ENGINE_VRAM_CAP_MIB
  --host-expert-layers N  experimental, store routed experts of the first N trunk layers in RAM
                          (0 to 40, default 0). GPU reads over PCIe can be much slower.
  --auto-host-experts  (default) choose the spill count once on load, keep it across reloads
  --spill-order IDS    measured permutation of all 40 layer IDs, comma separated
  --print-plan         print admission JSON without uploading weights or serving requests.
  --heap-snapshot FILE use a saved heap snapshot with --print-plan, no Vulkan access
  --list-devices       print the cards the Vulkan loader offers, and exit
  --mmproj FILE        vision projector: accept images in requests
  --image-min-tokens N, --image-max-tokens N
                       resize targets, 8 to 4096 (1024 both). Grid rounding can exceed the target.
  --image-strict-max   fit oversized grids within --image-max-tokens, even below the minimum target
  --vision-reserve MIB VRAM to keep free when the projector's weights go on the card (256)
  --park N             conversations parked in host memory, 0 to 64 (3). Zero disables parking.
  --park-budget GIB    shared budget for parked conversations, 1 to 1024 GiB (4).
                       Free host memory can further limit parking.
  --park-ckpt-keep N   checkpoints retained per parked conversation, newest first
                       (protected resume points always kept); 0 to 64 (48 = no cap)
  --host-cache-budget GIB  cap all host KV and checkpoint buffers, including resident and spare
                       planes, 1 to 1024 GiB. By default only heap headroom limits these buffers.
                       Model pages, token IDs and other process memory are separate.
  --preload            load the model into VRAM at start instead of with the first chat request
  --offline            refuse to listen on anything but a numeric loopback address. Inference works as
                       usual. The server never connects to another machine, with or without this
  --diagnostics        emit per-request JSON counters on stderr (no request content)
  --idle-unload SEC    free the card after SEC seconds without a request (0 disables)
  --unload-timeout SEC maximum wait for /unload and /sleep (defaults: unlimited and 60 s)
  --alias NAME         the model name in responses (amd-engine)

Sampling defaults, for requests that leave the field out (override the model profile)
  --temp N, --top-p N, --top-k N, --presence-penalty N

Requests (both off by default)
  --reasoning-budget N thinking budget of a request without \"thinking_budget_tokens\": N tokens, and at
                       most three quarters of max_tokens. 0 closes thinking immediately, -1 disables the cap
  --no-tools-note      a request without tools and without a system message gets one that says it has
                       no tools (else the model now and then makes up tool calls as text)

Generation (the defaults are the measured configuration)
  --kv q8|f16          K/V format. Defaults to f16 through --ctx 65536, q8 above it,
                       before dividing the context between sequences. Pin for comparisons.
  --kv-hot N           GPU ring tokens per sequence above 131072. Multiple of 1024
                       from 4096 to context minus 1024. Larger rings require more VRAM.
  --spec N             draft tokens per round, 0 to 3 (2)
  --margins A,B[,C]    finite values matching --spec 2 or 3 (default 0.5,1). --no-margins disables the gate
  --call-margins A,B,C inside tool calls: 3 MTP drafts verified by these margins (0.5,1,2 with --suffix
                       auto); --no-call-margins: the --spec / --margins policy there too
  --suffix auto|K      draft from an earlier occurrence of the last K tokens (auto); --no-suffix: never
  --shortlist N        static draft tokens (40960), rounded down in groups of 4096
                       0 for full vocabulary, otherwise at least 4096. Ignored with --spec 0
  --prefill FORMAT     f16, dense or split. Defaults to f16.
  --round-log FILE     append one JSON line per generation round to a regular non-GGUF file
  --test-token-log FILE  parity tests only: append the token IDs of each answer, which can be turned
                       back into its text. Needs --round-log

  -h, --help           this text
  --version            the version

Environment
  AMD_ENGINE_MODEL     path of the model's first shard or directory (see --model)
  AMD_ENGINE_NGRAM     optional host table, overridden by --ngram
  AMD_ENGINE_DEVICE    the card to open (see --device)
  AMD_ENGINE_VRAM_CAP_MIB  test ceiling in MiB, overridden by --vram-cap-mib
  AMD_ENGINE_DEVICE_KEEP_MIB  allocator headroom in MiB (default 256, minimum 64)
  CRIMSON_W12          1 requests up to 12 solo verify columns on an XTX (experimental, Q8).
  CRIMSON_DRAFT_BRIDGE  1 extends verified-by-target MTP proposals from unambiguous suffixes.
  CRIMSON_ADAPTIVE_MTP  1 shortens repeated unsuccessful solo MTP rounds outside tool calls.
  PF_F16               prefill format when --prefill is omitted
  PF_MAX_TOK           prompt tokens per prefill chunk, a multiple of 64 up to 2048.
                       Default 2048 on RX 7900 XT/XTX with f16 and enough VRAM, otherwise 1024.
  PF_BATCH_TOK         routed expert batch limit (auto, 0, 4096 or 8192). Auto on compatible XTX F16 loads.
  PF_XTX_PREFILL       V7 on the RX 7900 XTX (default 1). Set 0 to disable and restore the old batch default.
                       Auto tries 8192, then 4096 on RX 7900 XTX with 2048-token f16 chunks.

The model is opened at start and loaded into VRAM by the first chat request (--preload: at start).
";

/// Options that take a value.
const VALUES: [&str; 38] = [
    "--confirm-context",
    "--heap-snapshot",
    "--spill-order",
    "--park",
    "--park-budget",
    "--park-ckpt-keep",
    "--vram-cap-mib",
    "--host-cache-budget",
    "--host-expert-layers",
    "--seqs",
    "--reasoning-budget",
    "--model",
    "--host",
    "--port",
    "--ctx",
    "--kv",
    "--kv-hot",
    "--spec",
    "--margins",
    "--call-margins",
    "--shortlist",
    "--idle-unload",
    "--unload-timeout",
    "--round-log",
    "--test-token-log",
    "--suffix",
    "--prefill",
    "--mmproj",
    "--ngram",
    "--image-min-tokens",
    "--image-max-tokens",
    "--vision-reserve",
    "--device",
    "--alias",
    "--temp",
    "--top-p",
    "--top-k",
    "--presence-penalty",
];
/// Options without one.
const FLAGS: [&str; 14] = [
    "--experimental-context",
    "--offline",
    "--diagnostics",
    "--auto-host-experts",
    "--print-plan",
    "--hash-weights",
    "--print-config",
    "--image-strict-max",
    "--no-tools-note",
    "--no-margins",
    "--no-suffix",
    "--preload",
    "--no-call-margins",
    "--list-devices",
];

/// Iterate over checked options without mistaking a value such as an alias for a flag.
pub fn options(a: &[String]) -> impl Iterator<Item = (&str, Option<&str>)> {
    let mut args = a.iter().map(String::as_str);
    std::iter::from_fn(move || {
        let key = args.next()?;
        Some((
            key,
            if VALUES.contains(&key) {
                args.next()
            } else {
                None
            },
        ))
    })
}

/// What the command line asks for before the server starts.
#[derive(Debug, PartialEq, Eq)]
pub enum Early {
    Help,
    Version,
    ListDevices,
    /// Nothing: go on and serve.
    Serve,
}

/// Checks that every argument is known and every option has its value.
pub fn check(a: &[String]) -> Result<Early, String> {
    let mut seen = std::collections::HashSet::new();
    for (k, value) in options(a) {
        if !seen.insert(k) {
            return Err(format!("duplicate {k}"));
        }
        if k == "--help" || k == "-h" {
            return Ok(Early::Help);
        } else if k == "--version" {
            return Ok(Early::Version);
        } else if VALUES.contains(&k) {
            if value.is_none_or(|v| v.starts_with("--") || v == "-h") {
                return Err(format!("{k} needs a value"));
            }
        } else if k == "--list-devices" {
            if options(a).any(|(key, _)| key == "--print-config") {
                return Err("use either --list-devices or --print-config".into());
            }
            return Ok(Early::ListDevices);
        } else if !FLAGS.contains(&k) {
            return Err(format!("unknown argument {k:?}; --help lists the options"));
        }
    }
    Ok(Early::Serve)
}

pub fn wait_seconds(
    key: &str,
    value: Option<String>,
) -> Result<Option<std::time::Duration>, String> {
    let n: u32 = value
        .as_deref()
        .unwrap_or("0")
        .parse()
        .map_err(|_| format!("{key}: seconds"))?;
    Ok((n > 0).then(|| std::time::Duration::from_secs(u64::from(n))))
}

pub fn budget(value: Option<String>) -> Result<Option<usize>, String> {
    match value.as_deref() {
        None | Some("-1") => Ok(None),
        Some(n) => n
            .parse()
            .map(Some)
            .map_err(|_| "--reasoning-budget: -1 or a nonnegative token count".into()),
    }
}

pub fn address(host: &str, port: &str) -> String {
    if let Ok(ip) = host.parse::<std::net::Ipv6Addr>() {
        format!("[{ip}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// Check the prefill and cache overrides before decoder construction to report errors at
/// start and not a panic at the first request.
pub fn check_prefill_chunk() -> Result<(), String> {
    if let Ok(v) = std::env::var("PF_XTX_PREFILL")
        && !matches!(v.as_str(), "0" | "1")
    {
        return Err(format!("PF_XTX_PREFILL = {v}: expected 0 or 1"));
    }
    if let Ok(v) = std::env::var("PF_BATCH_TOK")
        && !matches!(v.as_str(), "auto" | "0" | "4096" | "8192")
    {
        return Err(format!(
            "PF_BATCH_TOK = {v}: expected auto, 0, 4096 or 8192"
        ));
    }
    if let Ok(v) = std::env::var("KV_HOT")
        && !matches!(v.parse::<u32>(),Ok(n) if (engine::attn::HOT_MIN..=1047552).contains(&n) && n.is_multiple_of(1024))
    {
        return Err(format!(
            "KV_HOT = {v}: expected a multiple of 1024 from 4096 to 1047552"
        ));
    }
    if let Ok(v) = std::env::var("KV_SLOTS")
        && !matches!(v.parse::<u32>(),Ok(n) if n==0 || (n.is_power_of_two() && (engine::attn::SLOTS_MIN..=131072).contains(&n)))
    {
        return Err(format!(
            "KV_SLOTS = {v}: zero or a power of two from 2048 to 131072"
        ));
    }
    let Ok(v) = std::env::var("PF_MAX_TOK") else {
        return Ok(());
    };
    let max = engine::decode::PF_MAX;
    match v.parse::<u32>() {
        Ok(n) if n.is_multiple_of(64) && (64..=max).contains(&n) => Ok(()),
        _ => Err(format!(
            "PF_MAX_TOK = {v}: a multiple of 64 from 64 to {max}"
        )),
    }
}

/// Keep unverified capacities out of normal serving. Check before opening the device.
pub fn check_context(
    ctx: u32,
    q8: bool,
    seqs: usize,
    experiment: bool,
    plan_or_confirmed: bool,
) -> Result<(), String> {
    match ctx {
        16384 | 32768 | 65536 | 98304 | 131072 | 262144 => Ok(()),
        393216 | 524288 | 786432 | 1048576 if !q8 || seqs != 1 => {
            Err(format!("--ctx {ctx} requires --kv q8 and --seqs 1"))
        }
        393216 | 524288 | 786432 | 1048576 if !experiment => {
            Err(format!("--ctx {ctx} requires --experimental-context"))
        }
        786432 | 1048576 if !plan_or_confirmed => Err(format!(
            "--ctx {ctx} requires --confirm-context {ctx} or --print-plan"
        )),
        393216 | 524288 | 786432 | 1048576 => Ok(()),
        _ => Err(format!(
            "--ctx {ctx}: 16384, 32768, 65536, 98304, 131072, 262144 or experimental 393216, 524288, 786432, 1048576"
        )),
    }
}

pub fn check_ring(ctx: u32, q8: bool, explicit: bool) -> Result<(), String> {
    use engine::attn::AttnCache;
    if ctx > 131072 && !explicit && std::env::var_os("KV_HOT").is_none() {
        let n = engine::attn::kv_slots(ctx, 0);
        let ring = AttnCache::bytes_hot(ctx, q8, engine::attn::HOT_MIN);
        if ring + AttnCache::slot_bytes(ctx, q8, n) > AttnCache::bytes(131072, true) {
            return Err(format!("KV_SLOTS = {n}: no room for an automatic hot ring"));
        }
    }
    Ok(())
}

pub fn kv_format(ctx: u32, explicit: Option<&str>) -> Result<bool, String> {
    match explicit {
        None => Ok(ctx > 65536),
        Some("q8") => Ok(true),
        Some("f16") => Ok(false),
        Some(o) => Err(format!("--kv {o}: q8 or f16")),
    }
}

pub fn kv_hot(ctx: u32, value: &str) -> Result<u32, String> {
    if ctx <= 131072 {
        return Err("--kv-hot requires a tiered --ctx above 131072".into());
    }
    value
        .parse::<u32>()
        .ok()
        .filter(|&n| (engine::attn::HOT_MIN..ctx).contains(&n) && n.is_multiple_of(1024))
        .ok_or_else(|| {
            format!(
                "--kv-hot {value}: expected a multiple of 1024 from 4096 to {}",
                ctx - 1024
            )
        })
}

/// Validate against the mandatory resident planes before opening the device.
pub fn host_cache_budget(gib: &str, resident: u64) -> Result<u64, String> {
    let n = gib
        .parse::<u64>()
        .ok()
        .filter(|v| (1..=1024).contains(v))
        .ok_or("--host-cache-budget: GiB, 1 to 1024")?
        << 30;
    if n < resident {
        return Err(format!(
            "--host-cache-budget {gib} GiB cannot fit the resident KV planes ({} MiB required before checkpoints)",
            resident.div_ceil(1 << 20)
        ));
    }
    Ok(n)
}

#[cfg(test)]
mod tests;
