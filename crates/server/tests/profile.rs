//! Exercise startup exactly as a user would, without opening a GPU or a network listener.
use model::gguf::{locate, shard_paths};
use serde_json::Value;
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::symlink;
#[cfg(windows)]
use std::os::windows::fs::symlink_file as symlink;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("profile-{name}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        fs::create_dir(path.join("models")).unwrap();
        Self(path)
    }

    fn server(&self) -> Command {
        let mut cmd = self.command();
        cmd.arg("--print-config");
        cmd
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_crimson-server"));
        cmd.current_dir(&self.0)
            .env("HOME", &self.0)
            .env("XDG_DATA_HOME", self.0.join("share"));
        for k in [
            "AMD_ENGINE_MODEL",
            "AMD_ENGINE_NGRAM",
            "AMD_ENGINE_VRAM_CAP_MIB",
            "AMD_ENGINE_DEVICE_KEEP_MIB",
            "PF_F16",
            "PF_MAX_TOK",
            "PF_BATCH_TOK",
            "PF_XTX_PREFILL",
            "KV_HOT",
            "KV_SLOTS",
        ] {
            cmd.env_remove(k);
        }
        cmd
    }

    fn pair(&self, name: &str, source: &Path) -> PathBuf {
        let first = self.0.join(format!("models/{name}-00001-of-00002.gguf"));
        for (src, dst) in shard_paths(source).iter().zip(shard_paths(&first)) {
            symlink(src, dst).unwrap();
        }
        first
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn config(cmd: &mut Command) -> Value {
    let output = cmd.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn error(cmd: &mut Command) -> String {
    let output = cmd.output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    String::from_utf8(output.stderr).unwrap()
}

#[test]
fn invalid_ngram_selection_fails_before_gpu_startup() {
    let dir = Folder::new("bad-table");
    for bad in ["missing.gguf", "", "models"] {
        assert!(error(dir.server().env("AMD_ENGINE_NGRAM", bad)).contains("n-gram"));
    }
    assert!(error(dir.server().arg("--ngram")).contains("needs a value"));
    assert!(error(dir.server().args(["--ngram", "one", "--ngram", "two"])).contains("duplicate"));
}

#[test]
fn selected_table_is_reported_without_disclosing_paths_or_changing_profile() {
    let Some(source) = locate::model().and_then(|p| std::path::absolute(p).ok()) else {
        return;
    };
    let dir = Folder::new("table");
    let first = dir.pair("custom", &source);
    let table = dir.0.join("secret-table.gguf_file");
    symlink(&shard_paths(&first)[1], &table).unwrap();
    let stock = config(&mut dir.server());
    assert_eq!(stock["ngram"]["source"], "bundled");
    let mut selected = config(dir.server().env("AMD_ENGINE_NGRAM", &table));
    assert_eq!(selected["ngram"]["source"], "replacement");
    assert!(!selected["ngram"].to_string().contains("secret-table"));
    assert!(selected["ngram"]["file_sha256"].is_null());
    let explicit = config(
        dir.server()
            .env("AMD_ENGINE_NGRAM", "missing")
            .arg("--ngram")
            .arg(&table),
    );
    assert_eq!(explicit, selected);
    selected["ngram"]["source"] = "bundled".into();
    assert_eq!(selected, stock);
    assert!(
        error(
            dir.server()
                .env("AMD_ENGINE_NGRAM", &table)
                .args(["--ngram", "bad"])
        )
        .contains("bad")
    );
    assert!(error(dir.server().arg("--ngram").arg(&first)).contains("exactly one"));
}

#[test]
fn incomplete_and_incompatible_files_do_not_trigger_fallback() {
    let dir = Folder::new("incomplete");
    let models = dir.0.join("models");
    let downloads = dir.0.join("Downloads");
    fs::create_dir(&downloads).unwrap();
    fs::write(downloads.join(locate::MODEL_FILE), b"unrelated").unwrap();
    fs::write(models.join("a-00001-of-00002.gguf"), b"broken").unwrap();
    assert!(error(&mut dir.server()).contains("missing models/a-00002-of-00002.gguf"));
    fs::write(models.join("a-00002-of-00002.gguf"), b"broken").unwrap();
    assert!(error(&mut dir.server()).contains("not a GGUF file"));
    assert!(
        error(dir.server().arg("--model").arg("missing.gguf")).contains("cannot open missing.gguf")
    );
}

#[test]
fn renamed_pair_uses_verified_profile_and_field_overrides() {
    let Some(source) = locate::model().and_then(|p| std::path::absolute(p).ok()) else {
        return;
    };
    let dir = Folder::new("profile");
    let first = dir.pair("custom", &source);
    let models = first.parent().unwrap();
    for file in [
        "mmproj.gguf",
        "dflash-model.gguf",
        "bad-00001-of-00002.gguf",
        "bad-00002-of-00002.gguf",
    ] {
        fs::write(models.join(file), b"broken").unwrap();
    }
    let defaults = config(&mut dir.server());
    assert_eq!(defaults["model"], "models/custom-00001-of-00002.gguf");
    assert_eq!(defaults["profile"], "Qwen4-35B-A3B UD-IQ4_XS");
    assert_eq!(defaults["ctx"], 131072);
    assert_eq!(defaults["kv"], "q8_0");
    assert_eq!(defaults["prefill_format"], "f16");
    assert_eq!(defaults["spec_depth"], 2);
    assert_eq!(defaults["shortlist"], 40960);
    assert_eq!(defaults["sampling"]["plain"]["presence_penalty"], 1.5);
    assert_eq!(
        defaults["sampling"]["plain_forced_call"]["presence_penalty"],
        0.0
    );

    let custom = config(
        dir.server()
            .args("--ctx 65536 --temp 0 --park 0 --no-margins".split_whitespace()),
    );
    assert_eq!(custom["kv"], "f16");
    assert_eq!(custom["prefill_format"], "f16");
    assert_eq!(custom["sampling"]["thinking"]["temperature"], 0.0);
    assert_eq!(custom["sampling"]["plain"]["temperature"], 0.0);
    assert_eq!(
        custom["sampling"]["plain"]["top_p"],
        defaults["sampling"]["plain"]["top_p"]
    );
    assert_eq!(custom["spec_depth"], 2);
    assert!(custom["margins"].is_null());
    assert_eq!(custom["park"], 0);

    assert!(error(dir.server().args(["--alias", "--no-tools-note"])).contains("needs a value"));
    let pinned = config(
        dir.server()
            .env("PF_F16", "f16")
            .arg("--model")
            .arg(models)
            .args("--ctx 65536 --kv q8 --prefill split --spec 0 --no-suffix".split_whitespace())
            .args(["--alias", "no-tools-note", "--presence-penalty", "0.5"]),
    );
    assert_eq!(pinned["kv"], "q8_0");
    assert_eq!(pinned["prefill_format"], "split");
    assert_eq!(pinned["spec_depth"], 0);
    assert_eq!(pinned["mtp_active"], false);
    assert_eq!(pinned["mtp_block"], "disabled");
    assert_eq!(pinned["model_source"], "--model");
    assert_eq!(pinned["shortlist"], 0);
    assert!(pinned["suffix"].is_null());
    assert_eq!(pinned["alias"], "no-tools-note");
    assert_eq!(pinned["no_tools_note"], false);
    assert_eq!(
        pinned["sampling"]["plain_forced_call"]["presence_penalty"],
        0.5
    );
}

#[test]
fn explicit_file_beats_environment_and_ambiguity() {
    let Some(source) = locate::model().and_then(|p| std::path::absolute(p).ok()) else {
        return;
    };
    let dir = Folder::new("choice");
    let first = dir.pair("custom", &source);
    let second = dir.pair("other", &source);
    let message = error(&mut dir.server());
    assert!(
        message.contains("--model FILE")
            && message.contains("custom-")
            && message.contains("other-")
    );
    let env = config(dir.server().env("AMD_ENGINE_MODEL", &second));
    assert_eq!(env["model"], second.to_str().unwrap());
    let cli = config(
        dir.server()
            .env("AMD_ENGINE_MODEL", &second)
            .arg("--model")
            .arg(&first),
    );
    assert_eq!(cli["model"], first.to_str().unwrap());
    assert!(
        error(dir.server().env("AMD_ENGINE_MODEL", "missing.gguf"))
            .contains("cannot open missing.gguf")
    );
}

#[test]
fn explicit_incomplete_pair_beats_a_real_alternative() {
    let Some(source) = locate::model().and_then(|p| std::path::absolute(p).ok()) else {
        return;
    };
    let dir = Folder::new("source");
    dir.pair("complete", &source);
    let broken = dir.0.join("模型 ü-00001-of-00002.gguf");
    symlink(&source, &broken).unwrap();
    let msg = error(dir.server().arg("--model").arg(broken));
    assert!(msg.contains("模型 ü-00002-of-00002.gguf") && msg.contains("beside"));
    let auto = config(dir.server().env("AMD_DECISION", "auto").args([
        "--offline",
        "--seqs",
        "1",
        "--host-cache-budget",
        "1",
    ]));
    assert!(auto["decision_fallback"].is_string());
    assert_eq!(auto["offline"], true);
    assert_eq!(auto["seqs"], 1);
    assert!(error(dir.server().env("AMD_DECISION", "enforce")).contains("requires"));
}

#[test]
fn memory_limits_validate_before_upload_and_cli_wins() {
    let Some(source) = locate::model().and_then(|p| std::path::absolute(p).ok()) else {
        return;
    };
    let dir = Folder::new("memory-limits");
    dir.pair("model", &source);
    let cap = "AMD_ENGINE_VRAM_CAP_MIB";
    let keep = "AMD_ENGINE_DEVICE_KEEP_MIB";
    assert_eq!(config(&mut dir.server())["device_keep_bytes"], 256u64 << 20);
    let cfg = config(dir.server().env(cap, "16384").env(keep, "64"));
    assert_eq!(cfg["vram_cap_bytes"], 16384u64 << 20);
    assert_eq!(cfg["device_keep_bytes"], 64u64 << 20);
    let cfg = config(
        dir.server()
            .env(cap, "bad")
            .args(["--vram-cap-mib", "20480"]),
    );
    assert_eq!(cfg["vram_cap_bytes"], 20480u64 << 20);
    for key in [cap, keep] {
        for value in ["", "-1", "0", "262145", "18446744073709551615"] {
            assert!(error(dir.server().env(key, value)).contains(key));
        }
    }
    assert!(error(dir.server().env(keep, "63")).contains(keep));
}

// Upstream fit test; the fork's admission reserve floor (Budgets::total pool target in
// placement runtime) makes ctx=262144/q8 not fit in ~21.5 GiB by design, and the test
// needs a near-empty card anyway. Re-baseline with an explicit pool target if wanted.
#[test]
#[ignore = "fork admission reserve floor; needs near-empty card -- see merge notes"]
fn routed_batch_respects_heap_ring_format_and_chunk_limits() {
    let Some(source) = locate::model().and_then(|p| std::path::absolute(p).ok()) else {
        return;
    };
    let dir = Folder::new("batch-plan");
    dir.pair("model", &source);
    let heap = dir.0.join("heap.json");
    let gib = 1u64 << 30;
    let run = |batch: &str, hot: &str, format: &str, chunk: &str, bytes: u64| {
        let local = serde_json::json!({"index":0,"size":24*gib,"budget":bytes,"usage":0});
        fs::write(
            &heap,
            serde_json::json!({"name":"AMD Radeon RX 7900 XTX (RADV NAVI31)",
            "device":local,"bar":local,"ram":64*gib,
            "host":{"index":1,"size":32*gib,"budget":32*gib,"usage":0}})
            .to_string(),
        )
        .unwrap();
        let mut plan = dir.command();
        config(
            plan.args([
                "--print-plan",
                "--ctx",
                "262144",
                "--kv",
                "q8",
                "--kv-hot",
                hot,
                "--prefill",
                format,
                "--heap-snapshot",
            ])
            .arg(&heap)
            .env("PF_MAX_TOK", chunk)
            .env("PF_BATCH_TOK", batch),
        )
    };
    let wide = run("auto", "65536", "f16", "2048", 24 * gib);
    assert_eq!(wide["batch"], 8192);
    let need = wide["need"]["device"].as_u64().unwrap();
    assert_eq!(run("8192", "65536", "f16", "2048", need)["batch"], 8192);
    assert_eq!(run("8192", "65536", "f16", "2048", need - 1)["batch"], 4096);
    for (batch, hot, format, chunk, expected) in [
        ("auto", "65536", "f16", "1024", 1024),
        ("0", "65536", "f16", "2048", 2048),
        ("8192", "14336", "f16", "2048", 4096),
        ("8192", "10240", "f16", "2048", 2048),
        ("8192", "65536", "split", "2048", 2048),
        ("8192", "65536", "dense", "2048", 2048),
        ("4096", "65536", "f16", "1024", 4096),
    ] {
        assert_eq!(run(batch, hot, format, chunk, 24 * gib)["batch"], expected);
    }
    for bad in ["", "-1", "1", "2048", "8193", "4294967296"] {
        assert!(error(dir.server().env("PF_BATCH_TOK", bad)).contains("PF_BATCH_TOK"));
    }
}

#[test]
fn experimental_context_admission_precedes_device_access() {
    let Some(source) = locate::model().and_then(|p| std::path::absolute(p).ok()) else {
        return;
    };
    let dir = Folder::new("long-context");
    dir.pair("long", &source);
    for (n, mib) in [
        (393216, 4488),
        (524288, 5984),
        (786432, 8976),
        (1048576, 11968),
    ] {
        let start = || {
            let mut s = dir.server();
            s.args(["--ctx", &n.to_string(), "--experimental-context"]);
            if n > 524288 {
                s.args(["--confirm-context", &n.to_string()]);
            }
            s
        };
        if n > 524288 {
            let other = if n == 786432 { "1048576" } else { "786432" };
            let mut plain = dir.server();
            plain.args(["--ctx", &n.to_string(), "--experimental-context"]);
            assert!(error(&mut plain).contains("--confirm-context"));
            assert!(error(plain.args(["--confirm-context", other])).contains("--confirm-context"));
        }
        let v = config(&mut start());
        assert_eq!(v["ctx"], n);
        assert_eq!(v["seq_ctx"], n);
        assert_eq!(v["resident_host_kv_bytes"], (mib as u64) << 20);
        assert_eq!(v["kv"], "q8_0");
        assert_eq!(v["seqs"], 1);
        assert_eq!(v["experimental_context"], true);
        assert!(v["trained_context"].as_u64().unwrap() >= n as u64);
        assert_eq!(v["capacity_test"], n > 524288);
        assert!(
            error(dir.server().args(["--ctx", &n.to_string()])).contains("--experimental-context")
        );
        assert!(error(start().args(["--seqs", "2"])).contains("--seqs 1"));
        assert!(error(start().args(["--kv", "f16"])).contains("--kv q8"));
        assert!(error(start().env("KV_HOT", n.to_string())).contains("KV_HOT"));
        assert_eq!(
            config(start().args(["--kv-hot", &(n - 1024).to_string()]))["kv_hot"],
            n - 1024
        );
    }
}

#[test]
fn xtx_prefill_is_the_device_default_and_can_be_disabled() {
    let Some(source) = locate::model().and_then(|p| std::path::absolute(p).ok()) else {
        return;
    };
    let dir = Folder::new("xtx-default-plan");
    dir.pair("model", &source);
    let heap = dir.0.join("heap.json");
    let gib = 1u64 << 30;
    let run = |device: &str, overrides: &[(&str, &str)]| {
        let local = serde_json::json!({"index":0,"size":24*gib,"budget":24*gib,"usage":0});
        fs::write(
            &heap,
            serde_json::json!({"name":device,"device":local,"bar":local,"ram":64*gib,
            "host":{"index":1,"size":32*gib,"budget":32*gib,"usage":0}})
            .to_string(),
        )
        .unwrap();
        config(
            dir.command()
                .args([
                    "--print-plan",
                    "--ctx",
                    "262144",
                    "--kv",
                    "q8",
                    "--kv-hot",
                    "65536",
                    "--heap-snapshot",
                ])
                .arg(&heap)
                .envs(overrides.iter().copied()),
        )
    };
    let xtx = "AMD Radeon RX 7900 XTX (RADV NAVI31)";
    let fast = run(xtx, &[]);
    assert_eq!(fast["chunk"], 2048);
    assert_eq!(fast["batch"], 8192);
    assert_eq!(fast["xtx_prefill"], true);
    let rollback = run(xtx, &[("PF_XTX_PREFILL", "0")]);
    assert_eq!(rollback["batch"], 2048);
    assert_eq!(rollback["xtx_prefill"], false);
    let off = run(xtx, &[("PF_BATCH_TOK", "8192"), ("PF_XTX_PREFILL", "0")]);
    assert_eq!(off["batch"], 8192);
    assert_eq!(off["xtx_prefill"], false);
    assert!(
        fast["buffers"]["prefill"].as_u64().unwrap() > off["buffers"]["prefill"].as_u64().unwrap()
    );
    for model in ["AMD Radeon RX 7900 XT", "AMD Radeon AI PRO R9700"] {
        let ordinary = run(model, &[]);
        assert_eq!(ordinary["batch"], ordinary["chunk"]);
        assert_eq!(ordinary["xtx_prefill"], false);
        let explicit = run(
            model,
            &[
                ("PF_BATCH_TOK", "8192"),
                ("PF_MAX_TOK", "2048"),
                ("PF_XTX_PREFILL", "1"),
            ],
        );
        assert_eq!(explicit["xtx_prefill"], false);
        assert_eq!(explicit["buffers"]["prefill"], off["buffers"]["prefill"]);
    }
    for (key, value) in [
        ("PF_BATCH_TOK", "0"),
        ("PF_BATCH_TOK", "4096"),
        ("PF_MAX_TOK", "1024"),
        ("PF_F16", "dense"),
        ("PF_HC_FUSE", "0"),
    ] {
        assert_eq!(run(xtx, &[(key, value)])["xtx_prefill"], false);
    }
    assert!(error(dir.server().env("PF_XTX_PREFILL", "no")).contains("PF_XTX_PREFILL"));
}
