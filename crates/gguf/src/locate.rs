//! Where the files around the engine are found: the model's first shard, the vision projector and
//! the benchmark prompts. The model crate also checks for renamed pairs in the model directories.
//!
//! Model: `AMD_ENGINE_MODEL` if set (and nothing else then), otherwise the first that exists of
//! `./models/`, the build checkout's `models/` (source builds only), `$XDG_DATA_HOME/amd-engine/`
//! (`~/.local/share/amd-engine/`) and `~/Downloads/`.
//! N-gram table: `AMD_ENGINE_NGRAM` if it names an existing file (see [`ngram`]).
//! Projector: `AMD_MMPROJ` if set, otherwise beside the model, then the same directories.
//! DFlash2 drafter (optional): `AMD_DFLASH` if set, otherwise beside the model or in the same directories,
//! directly or under `Qwen4-35B-A3B-dflash2-unsloth/`.
//! Reference build of llama.cpp (parity tests only): `AMD_ENGINE_LLAMA_REF`, otherwise
//! `~/llama.cpp-qwen4/build-ref`.
//! Prompts: `AMD_ENGINE_WORKLOADS` if set, then `./bench/workloads/`, then `bench/workloads/` of the
//! checkout this crate was built from (source builds only).

use std::path::{Path, PathBuf};

/// File name of the model's first shard (Unsloth UD-IQ4_XS).
pub const MODEL_FILE: &str = "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
/// File name of the vision projector.
pub const MMPROJ_FILE: &str = "Qwen4-35B-A3B-mmproj-BF16.gguf";

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Portable XTX bundles must never search or disclose the builder's checkout.
/// Cargo tracks changes to option_env! when switching between build modes.
pub fn build_checkout() -> Option<&'static Path> {
    if option_env!("AMD_ENGINE_PORTABLE").is_some() {
        return None;
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2)
}

/// Dedicated model directories, in search order. Downloads is a fallback for known filenames only.
pub fn model_dirs() -> Vec<PathBuf> {
    let home = env_path("HOME");
    let mut dirs = vec![PathBuf::from("models")];
    // Cargo runs each test in its crate directory. Keep an explicit cwd-local
    // model first, then try the same checkout fallback as the benchmark prompts.
    if let Some(checkout) = build_checkout()
        && std::env::current_dir().as_deref().ok() != Some(checkout)
    {
        dirs.push(checkout.join("models"));
    }
    if let Some(share) =
        env_path("XDG_DATA_HOME").or_else(|| home.as_ref().map(|h| h.join(".local/share")))
    {
        dirs.push(share.join("amd-engine"));
    }
    dirs
}

fn data_dirs() -> Vec<PathBuf> {
    let mut dirs = model_dirs();
    dirs.extend(env_path("HOME").map(|h| h.join("Downloads")));
    dirs
}

pub fn model_override() -> Option<PathBuf> {
    env_path("AMD_ENGINE_MODEL")
}

/// Every path the model's first shard is looked for at, in order.
pub fn model_candidates() -> Vec<PathBuf> {
    match model_override() {
        Some(p) => vec![p],
        None => data_dirs()
            .into_iter()
            .map(|d| d.join(MODEL_FILE))
            .collect(),
    }
}

/// The model's first shard, if one of [`model_candidates`] exists.
pub fn model() -> Option<PathBuf> {
    model_candidates().into_iter().find(|p| p.is_file())
}

fn tried(paths: &[PathBuf]) -> String {
    let list: Vec<String> = paths.iter().map(|p| p.display().to_string()).collect();
    list.join(", ")
}

/// [`model`], or a message that names every path tried.
pub fn find_model() -> Result<PathBuf, String> {
    model().ok_or_else(|| {
        format!(
            "model not found (tried {}); set AMD_ENGINE_MODEL to the path of {MODEL_FILE}",
            tried(&model_candidates())
        )
    })
}

/// The path to open: [`model`], or else the first of [`model_candidates`] after a line on stderr that
/// names every path tried. For tests and tools: the ones that skip without the model see a path that
/// does not exist, the others fail on it with that line above their error.
pub fn model_path() -> PathBuf {
    find_model().unwrap_or_else(|e| {
        eprintln!("{e}");
        model_candidates().swap_remove(0)
    })
}

/// The n-gram table file `AMD_ENGINE_NGRAM` names, if it exists: a GGUF holding only
/// `per_layer_token_embd.weight` ([`crate::Model::open_with_ngram`]). None = the table
/// comes from the model's own shards.
pub fn ngram() -> Option<PathBuf> {
    env_path("AMD_ENGINE_NGRAM").filter(|p| p.is_file())
}

/// Every path the vision projector is looked for at, in order.
pub fn mmproj_candidates() -> Vec<PathBuf> {
    if let Some(p) = env_path("AMD_MMPROJ") {
        return vec![p];
    }
    let beside = model().and_then(|m| Some(m.parent()?.join(MMPROJ_FILE)));
    let mut all: Vec<PathBuf> = beside.into_iter().collect();
    for p in data_dirs().into_iter().map(|d| d.join(MMPROJ_FILE)) {
        if !all.contains(&p) {
            all.push(p);
        }
    }
    all
}

/// The vision projector, if one of [`mmproj_candidates`] exists.
pub fn mmproj() -> Option<PathBuf> {
    mmproj_candidates().into_iter().find(|p| p.is_file())
}

/// The path to open: [`mmproj`], or else the first of [`mmproj_candidates`] after a line on stderr
/// that names every path tried.
pub fn mmproj_path() -> PathBuf {
    mmproj().unwrap_or_else(|| {
        let all = mmproj_candidates();
        eprintln!(
            "vision projector not found (tried {}); set AMD_MMPROJ to the path of {MMPROJ_FILE}",
            tried(&all)
        );
        all.into_iter().next().unwrap()
    })
}

/// File names of the DFlash2 drafter (Unsloth's GGUF conversions of RadixArk's drafter; TODO DF).
pub const DFLASH_FILES: [&str; 2] = [
    "dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
    "dflash-Qwen4-35B-A3B-Q8_0.gguf",
];
/// Directory the drafter files were downloaded into, beside the model.
pub const DFLASH_DIR: &str = "Qwen4-35B-A3B-dflash2-unsloth";

/// The DFlash2 drafter file `name` (one of [`DFLASH_FILES`]): `AMD_DFLASH` if set, otherwise the first
/// that exists of `<dir>/<name>` and `<dir>/Qwen4-35B-A3B-dflash2-unsloth/<name>` over the model's
/// directory and the data directories.
pub fn dflash(name: &str) -> Option<PathBuf> {
    if let Some(p) = env_path("AMD_DFLASH") {
        return p.is_file().then_some(p);
    }
    let beside = model().and_then(|m| Some(m.parent()?.to_path_buf()));
    beside
        .into_iter()
        .chain(data_dirs())
        .flat_map(|d| [d.join(name), d.join(DFLASH_DIR).join(name)])
        .find(|p| p.is_file())
}

/// The CPU-only llama.cpp build some parity tests compare against (its `bin/` holds `llama-tokenize`,
/// `llama-debug` and `libggml-base.so`): `AMD_ENGINE_LLAMA_REF`, otherwise
/// `~/llama.cpp-qwen4/build-ref`. Those tests skip when it is absent.
pub fn reference_build() -> PathBuf {
    env_path("AMD_ENGINE_LLAMA_REF").unwrap_or_else(|| {
        env_path("HOME")
            .unwrap_or_default()
            .join("llama.cpp-qwen4/build-ref")
    })
}

/// The directories benchmark prompts and captured requests are looked for in, in order.
pub fn workload_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = env_path("AMD_ENGINE_WORKLOADS").into_iter().collect();
    dirs.push(PathBuf::from("bench/workloads"));
    if let Some(checkout) = build_checkout() {
        dirs.push(checkout.join("bench/workloads"));
    }
    dirs
}

fn find_workload(name: &str, extensions: &[&str]) -> Option<PathBuf> {
    if name.contains('/') {
        return Some(PathBuf::from(name)).filter(|p| p.is_file());
    }
    workload_dirs().iter().find_map(|d| {
        extensions
            .iter()
            .map(|e| d.join(format!("{name}.{e}")))
            .find(|p| p.is_file())
    })
}

/// A workload by name: `NAME.json` (a captured request) before `NAME.txt` (a prompt) in each of
/// [`workload_dirs`]. A name with a `/` is taken as the path of the file itself.
pub fn workload(name: &str) -> Option<PathBuf> {
    find_workload(name, &["json", "txt"])
}

/// The prompt file `NAME.txt` (`NAME` with or without the extension), for tests and tools that
/// cannot run without it.
pub fn prompt_path(name: &str) -> PathBuf {
    let name = name.strip_suffix(".txt").unwrap_or(name);
    find_workload(name, &["txt"]).unwrap_or_else(|| {
        panic!(
            "prompt {name}.txt not found (tried {}); set AMD_ENGINE_WORKLOADS to its directory",
            tried(&workload_dirs())
        )
    })
}

/// The text of [`prompt_path`].
pub fn prompt(name: &str) -> String {
    let path = prompt_path(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkout_fallback_is_only_for_source_builds() {
        let checkout = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .unwrap();
        let dirs = model_dirs();
        assert_eq!(dirs[0], Path::new("models"));
        let source = option_env!("AMD_ENGINE_PORTABLE").is_none();
        assert_eq!(dirs.contains(&checkout.join("models")), source);
        assert_eq!(
            workload_dirs().contains(&checkout.join("bench/workloads")),
            source
        );
    }

    #[test]
    fn tracked_prompts_are_found() {
        if option_env!("AMD_ENGINE_PORTABLE").is_some() {
            assert_eq!(
                workload_dirs().last().unwrap(),
                Path::new("bench/workloads")
            );
            return;
        }
        for name in ["copy", "reason", "long", "long80k", "novel", "doc"] {
            assert!(prompt_path(name).is_file(), "{name}");
        }
        assert_eq!(prompt_path("copy.txt"), prompt_path("copy"));
        assert!(workload("qwen-toolcall").is_some_and(|p| p.extension().unwrap() == "json"));
        assert!(workload("no-such-workload").is_none());
    }
}
