//! The per-round log of the engine thread (TODO B6).

use engine::spec;
use std::path::Path;

/// The log file of [`Options::round_log`], appended to; `None` (reported, not fatal) if it cannot be
/// opened.
pub fn open(p: &Path) -> Option<std::io::BufWriter<std::fs::File>> {
    append(p, 0o666)
        .map_err(|e| eprintln!("engine: round log {}: {e}", p.display()))
        .ok()
        .map(std::io::BufWriter::new)
}

/// Opens an existing log or creates it with `mode`, less the umask.
fn append(p: &Path, mode: u32) -> std::io::Result<std::fs::File> {
    use std::{
        fs::File,
        io::{ErrorKind, Read},
    };
    if p.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return Err(ErrorKind::InvalidInput.into());
    }
    let mut options = File::options();
    options.append(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, mode);
    #[cfg(not(unix))]
    let _ = mode;
    match options.clone().create_new(true).open(p) {
        Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
        other => return other,
    }
    // A projector, table or selected shard can be renamed or aliased.
    // Validate the existing file read-only before requesting write access.
    #[cfg(target_os = "linux")]
    let mut file = artifact::open(p)?;
    #[cfg(not(target_os = "linux"))]
    let mut file = File::open(p)?;
    let mut header = [0; 4];
    if !file.metadata()?.is_file()
        || (file.metadata()?.len() >= 4 && {
            file.read_exact(&mut header)?;
            &header == b"GGUF"
        })
    {
        return Err(ErrorKind::InvalidInput.into());
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        options.open(format!("/proc/self/fd/{}", file.as_raw_fd()))
    }
    #[cfg(not(target_os = "linux"))]
    options.open(p)
}

/// `--test-token-log`. An option and not a variable, so that no server inherits it from a test.
pub fn token_log(
    path: Option<String>,
    opt: &crate::engine_worker::Options,
) -> Result<Option<std::path::PathBuf>, String> {
    if path.is_some() {
        if opt.round_log.is_none() {
            return Err("--test-token-log needs --round-log".into());
        }
        eprintln!("crimson-server: --test-token-log keeps the content of every answer on disk");
    }
    Ok(path.map(Into::into))
}

/// Parity runs only. Reversible token IDs never go to a normal round log.
pub fn write_tokens(path: &Path, prompt_n: usize, seed: u32, ids: &[u32]) {
    let row = serde_json::json!({"seed": seed, "prompt_n": prompt_n, "ids": ids});
    let result = append(path, 0o600)
        .and_then(|mut file| std::io::Write::write_fmt(&mut file, format_args!("{row}\n")));
    if let Err(e) = result {
        eprintln!("engine: test token log: {e}");
    }
}

/// One JSON line per round of `g`: request time (Unix seconds), prompt length, seed, then the
/// fields of [`spec::RoundLog`]. The first line also carries the request-end shelf snapshot
/// (`cm`, XT80) when present. Write errors are reported once per request and otherwise ignored.
pub fn write_rounds(
    f: &mut impl std::io::Write,
    prompt: &[u32],
    seed: u32,
    g: &spec::Generated,
    cm: Option<&spec::CacheMemory>,
) {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let r3 = |x: f32| (x as f64 * 1e3).round() / 1e3;
    let mut r = Ok(());
    for (i, l) in g.stats.log.iter().enumerate() {
        let mut line = serde_json::json!({
            "t": (t * 1e3).round() / 1e3, "prompt_n": prompt.len(), "seed": seed,
            "pos": l.pos, "source": l.source.as_str(),
            "drafted": l.drafted, "verified": l.verified, "accepted": l.accepted,
            "match_k": l.match_k, "region": l.region.map(|r| r.as_str()),
            "margins": l.margins.iter().map(|&m| (m as f64 * 1e4).round() / 1e4).collect::<Vec<_>>(),
            "short_miss": l.short_miss,
            "draft_ms": r3(l.draft_ms), "verify_ms": r3(l.verify_ms), "round_ms": r3(l.round_ms),
            "moe_misses": l.moe_misses, "moe_miss_runs": l.moe_miss_runs,
            "moe_dma_bytes": l.moe_dma_bytes, "moe_dma_ms": r3(l.moe_dma_ms),
            "moe_miss_ids": l.moe_miss_ids,
        });
        if i == 0 {
            // XT80 follow-up: resume depth per request (replay = prompt_n - reused is
            // the re-processed suffix; prompt_ms prices it). Generation rounds alone
            // cannot show this, which hid eviction-driven re-prefills.
            line["prompt_ms"] = r3((g.stats.prompt_s * 1e3) as f32).into();
            line["reused"] = g.stats.reused.into();
            line["prefix"] = g.stats.prefix.into();
            if let Some(cm) = cm {
                line["shelf_bytes"] = (cm.parked_payload_bytes + cm.parked_token_bytes).into();
                line["parked_plane_bytes"] = cm.parked_plane_bytes.into();
                line["spare_kv_bytes"] = cm.buffers.spare_kv_bytes.into();
                line["host_total_bytes"] = cm.buffers.total_bytes.into();
                line["host_peak_bytes"] = cm.buffers.peak_bytes.into();
                line["page_hits"] = cm.buffers.page_hits.into();
                line["page_copies"] = cm.buffers.page_copies.into();
                line["page_skips"] = cm.buffers.page_skips.into();
                line["page_branch_skips"] = cm.buffers.page_branch_skips.into();
                line["page_shared_traversals"] = cm.buffers.page_shared_traversals.into();
            }
        }
        r = r.and_then(|_| writeln!(f, "{line}"));
    }
    if let Err(e) = r.and_then(|_| f.flush()) {
        eprintln!("engine: round log: {e}");
    }
}

#[test]
fn round_log_refuses_weights_even_under_an_alias() {
    use std::{fs, io::Write};
    let root = std::env::temp_dir().join(format!("round-test-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let model = root.join("first.gguf");
    let alias = root.join("data");
    let log = root.join("rounds");
    fs::write(&model, b"GGUF fixture").unwrap();
    fs::hard_link(&model, &alias).unwrap();
    assert!(open(&model).is_none());
    assert!(open(&alias).is_none());
    for _ in 0..2 {
        writeln!(open(&log).unwrap(), "{{}}").unwrap();
    }
    assert_eq!(fs::read(&log).unwrap(), b"{}\n{}\n");
    assert_eq!(fs::read(&model).unwrap(), b"GGUF fixture");
    fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
#[test]
fn token_ids_need_the_option_and_stay_private() {
    use std::{fs, os::unix::fs::PermissionsExt};
    let mut opt = crate::engine_worker::Options::serving();
    assert_eq!(token_log(None, &opt), Ok(None));
    assert!(token_log(Some("ids".into()), &opt).is_err());
    opt.round_log = Some("rounds".into());
    assert_eq!(token_log(Some("ids".into()), &opt), Ok(Some("ids".into())));
    let path = std::env::temp_dir().join(format!("token-test-{}", std::process::id()));
    write_tokens(&path, 3, 1, &[7, 8]);
    write_tokens(&path, 3, 2, &[9]);
    assert_eq!(fs::read_to_string(&path).unwrap().lines().count(), 2);
    let mode = fs::metadata(&path).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);
    fs::remove_file(path).unwrap();
}
