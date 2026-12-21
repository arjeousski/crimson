//! Chunk size and number format of the prefill, per decoder thread.

/// Hard limit on the configured prefill chunk size.
pub const PF_MAX: u32 = if cfg!(feature = "kernel-tuning") {
    4096
} else {
    2048
};

/// Most tokens of an expert batch (`batch.rs`).
pub const BATCH_MAX: u32 = 8192;

// A worker owns one decoder and its scratch for the lifetime of a load.
// Other threads must never change the layout under a recorded dispatch.
thread_local! {
    // (chunk, batch)
    static SERVING: std::cell::Cell<Option<(u32, u32)>> = const { std::cell::Cell::new(None) };
}
static CONFIGURED: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();

pub(super) struct Load(std::marker::PhantomData<std::rc::Rc<()>>);
impl Load {
    pub(super) fn start(n: u32, batch: u32) -> Self {
        assert!(
            SERVING.get().is_none(),
            "a server decoder is already active on this thread"
        );
        SERVING.set(Some((n, batch)));
        Self(std::marker::PhantomData)
    }
}
impl Drop for Load {
    fn drop(&mut self) {
        SERVING.set(None);
    }
}

#[test]
fn reload_can_shrink_and_grow() {
    for n in [2048, 1024, 2048] {
        let _load = Load::start(n, 2 * n);
        assert_eq!((pf_max(), pf_batch()), (n, 2 * n));
    }
    assert_eq!(SERVING.get(), None);
}

pub(super) fn configured_chunk() -> Option<u32> {
    std::env::var("PF_MAX_TOK").ok().map(|v| {
        let n: u32 = v.parse().expect("PF_MAX_TOK");
        assert!(
            n.is_multiple_of(64) && (64..=PF_MAX).contains(&n),
            "PF_MAX_TOK = {n}"
        );
        n
    })
}

/// The server selects a chunk at load (`select_server_chunk`); standalone library users
/// keep the 1,024-token baseline. A non-destructive read: callers before the selection
/// see the configured value or the baseline without locking the serving chunk — a frozen
/// chunk during decoder construction (reserve sizing) made the auto-promotion in
/// `select_server_chunk` unreachable on every server path (XT59).
pub fn pf_max() -> u32 {
    SERVING
        .get()
        .map(|s| s.0)
        .or_else(|| *CONFIGURED.get_or_init(configured_chunk))
        .unwrap_or(1024)
}

/// Tokens one [`crate::decode::Decoder::prefill`] call takes at most: an expert batch, or [`pf_max`]
/// without batches. The server selects it at load; library users get batches with `PF_BATCH_TOK`.
pub fn pf_batch() -> u32 {
    static SET: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    SERVING.get().map(|s| s.1).unwrap_or_else(|| {
        let n = *SET.get_or_init(configured_batch);
        batch_for(n.unwrap_or(0), pf_max())
    })
}

/// Auto is resolved against the actual device in batch_candidates.
/// Standalone, unplanned library calls stay within one chunk.
pub(super) fn configured_batch() -> Option<u32> {
    match std::env::var("PF_BATCH_TOK").as_deref() {
        Ok("auto") => None,
        Err(std::env::VarError::NotPresent) if super::xtx::eligible(None, 2048, BATCH_MAX) => None,
        Ok("4096") => Some(4096),
        Ok("8192") => Some(BATCH_MAX),
        _ => Some(0),
    }
}

/// The batch that chunks of `chunk` tokens can have within `n` tokens: whole chunks, and one chunk
/// (no batches) where the routed experts do not run on the fused single-f16 kernels.
pub(super) fn batch_for(n: u32, chunk: u32) -> u32 {
    let set = |key: &str, v: &str| std::env::var(key).is_ok_and(|x| x == v);
    let fused = prefill_format() == PrefillFormat::F16
        && super::exp_fuse(false)
        && !set("PF_EXP_GU", "0")
        && !set("PF_MOE_MV", "1")
        && !set("PF_EXACT", "1");
    // These passes inspect a single chunk after its submission. A batch
    // reuses the same scratch for several chunks before that fence.
    let single = (set("PF_STAGE_EXTEND", "1") && !cfg!(feature = "kv-sweep"))
        || (super::trace::rf_gather() && !super::survey::enabled())
        || super::profile::enabled()
        || super::stage_stats::enabled();
    if fused && !single && matches!(chunk, 1024 | 2048) && std::env::var_os("PF_LAYERS").is_none() {
        (n / chunk * chunk).max(chunk)
    } else {
        chunk
    }
}

/// Number format of the prefill products (TODO F7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillFormat {
    /// Operands in two f16 parts (about 22 bits): two or three products per multiply.
    Split,
    /// Dense products on single f16 operands, routed experts in two products.
    Dense,
    /// Single f16 operands everywhere: one product per multiply.
    F16,
}

impl PrefillFormat {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "0" | "split" => Some(Self::Split),
            "dense" => Some(Self::Dense),
            "1" | "f16" => Some(Self::F16),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Split => "split",
            Self::Dense => "dense",
            Self::F16 => "f16",
        }
    }
}

static PF_FORMAT: std::sync::OnceLock<PrefillFormat> = std::sync::OnceLock::new();

/// Pin a resolved command-line format before the first use, once.
pub fn set_prefill_format(f: PrefillFormat) {
    PF_FORMAT.set(f).expect("the prefill format is already set");
}

/// The server resolves CLI, environment and profile in that order. Standalone callers
/// without a pinned format can still use `PF_F16` (`0` / `split`, `dense`, `1` / `f16`).
pub fn prefill_format() -> PrefillFormat {
    if let Some(&format) = PF_FORMAT.get() {
        return format;
    }
    match std::env::var("PF_F16") {
        Ok(v) => PrefillFormat::parse(&v).unwrap_or_else(|| panic!("PF_F16 = {v}")),
        Err(_) => PrefillFormat::Split,
    }
}

/// Check the tuning paths before allocating buffers. Return whether D3 was requested.
#[cfg(feature = "kernel-tuning")]
pub(super) fn check_experiments(t: u64, split: bool, hot: u32, family: u64) -> gpu::Result<bool> {
    use super::{exp_fuse, gdn, gdn_s};
    if hot != 0 && t > u64::from(hot) {
        return Err(gpu::Error::Shader("prefill chunk exceeds KV ring".into()));
    }
    // Without fused packing the routed SwiGLU grid can exceed 65535 workgroups.
    let enabled = |key| std::env::var(key).is_ok_and(|v| v == "1");
    if t > 2048 && (!exp_fuse(split) || enabled("PF_MOE_MV") || enabled("PF_EXACT")) {
        return Err(gpu::Error::Shader(
            "chunks above 2048 require single f16 and fused expert packing".into(),
        ));
    }
    if !enabled("PF_GDN_PREP") {
        return Ok(false);
    }
    if split || enabled("PF_EXACT") {
        return Err(gpu::Error::Shader(
            "PF_GDN_PREP requires single f16 prefill".into(),
        ));
    }
    let used = gdn_s(0, t, 0, split).1;
    if used + t / 16 * gdn::PREP_BYTES > family {
        return Err(gpu::Error::Shader("GDN prep exceeds family scratch".into()));
    }
    Ok(true)
}

#[cfg(all(test, feature = "kernel-tuning"))]
#[test]
fn large_chunks_must_fit_ring_and_use_single_f16() {
    assert!(check_experiments(4096, false, 2048, u64::MAX).is_err());
    assert!(check_experiments(4096, true, 0, u64::MAX).is_err());
}

/// Operands of the routed experts in two f16 parts ([`prefill_format`] split or dense). The scratch is
/// laid out for this form.
pub(super) fn split() -> bool {
    prefill_format() != PrefillFormat::F16
}

/// Operands of the dense products in two f16 parts ([`prefill_format`] split only).
pub(super) fn dense_split() -> bool {
    prefill_format() == PrefillFormat::Split
}

/// The MTP block's input of a tile in one dispatch (`pf_mtp_in`), the default since TODO F5;
/// `PF_MTP_BATCH=0` = one `mtp_in` dispatch per token.
pub(super) fn mtp_batch() -> bool {
    std::env::var("PF_MTP_BATCH").map_or(true, |v| v == "1")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pf_max_does_not_lock_the_chunk() {
        // XT59 regression: `pf_max()` must stay a non-destructive read so
        // `select_server_chunk()` can still run the auto-promotion check at load.
        // If this fails, the serving chunk got frozen before the server's selection point.
        let v = pf_max();
        assert!(
            SERVING.get().is_none(),
            "pf_max() locked the serving chunk (XT59 race is back)"
        );
        assert_eq!(v, configured_chunk().unwrap_or(1024));
    }
}
