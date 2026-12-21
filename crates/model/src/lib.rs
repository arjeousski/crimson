//! The one model this engine runs: Qwen4-35B-A3B, GGUF arch `qwen4exp`, Unsloth UD-IQ4_XS.
//!
//! `Config` reads the hyperparameters and refuses anything that differs from the expected shape
//! (this engine is not general). `Weights` gives typed per-layer views; fused GGUF tensors are split
//! into named row ranges (`research/01-model-spec.md` §2):
//! - `attn_qkv_gate` [12288 rows] = q 0..2048 | k 2048..4096 | v 4096..8192 | z 8192..12288
//! - `ssm_beta_alpha` [64 rows]   = beta 0..32 | alpha 32..64
//! - `hc_{attn,ffn}_down_inject` [260 rows] = down 0..256 | inject 256..260
//! - `attn_q` [8192 rows] is interleaved per head: q of head h = rows 512h..512h+256, gate = 512h+256..512h+512

use gguf::{GgmlType, Model, TensorInfo};

pub use gguf;

pub mod ngram;
pub mod ple;

mod config;
pub use config::*;
mod discover;
pub use discover::{default_model, model_source, resolve_model};
pub mod draft;
mod load;
pub mod verify;

#[derive(Debug)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
impl From<gguf::Error> for Error {
    fn from(e: gguf::Error) -> Self {
        Error(e.to_string())
    }
}
pub type Result<T> = std::result::Result<T, Error>;

/// A row range of a GGUF tensor viewed as a matrix of `cols` columns.
#[derive(Debug, Clone)]
pub struct View {
    pub t: TensorInfo,
    pub row0: u64,
    pub rows: u64,
}

impl View {
    pub fn whole(t: &TensorInfo) -> View {
        View {
            t: t.clone(),
            row0: 0,
            rows: t.n_rows(),
        }
    }
    pub fn sub(&self, r0: u64, n: u64) -> View {
        assert!(
            r0 + n <= self.rows,
            "{}: sub-view {r0}+{n} of {}",
            self.t.name,
            self.rows
        );
        View {
            t: self.t.clone(),
            row0: self.row0 + r0,
            rows: n,
        }
    }
    pub fn cols(&self) -> u64 {
        self.t.row_len()
    }
    pub fn ty(&self) -> GgmlType {
        self.t.ty
    }
    pub fn bytes<'m>(&self, m: &'m Model) -> &'m [u8] {
        m.rows(&self.t, self.row0, self.rows)
    }
    /// Dequantise rows `[r0, r0+n)` of this view to f32 (row-major).
    pub fn dequant_rows(&self, m: &Model, r0: u64, n: u64) -> Vec<f32> {
        assert!(r0 + n <= self.rows);
        quant::dequantize_rows(m, &self.t, self.row0 + r0, n)
    }

    /// Dequantise rows `[r0, r0+n)` into `out` (row-major), no allocation.
    pub fn dequant_rows_into(&self, m: &Model, r0: u64, n: u64, out: &mut [f32]) {
        assert!(r0 + n <= self.rows);
        quant::dequantize_rows_into(m, &self.t, self.row0 + r0, n, out);
    }
    pub fn dequant(&self, m: &Model) -> Vec<f32> {
        self.dequant_rows(m, 0, self.rows)
    }
}

/// Weights of one routed-expert stack ([n_expert] × rows × cols, stored as one 3-D tensor).
#[derive(Debug, Clone)]
pub struct Experts {
    pub t: TensorInfo,
    pub n_expert: u64,
    pub rows_per_expert: u64,
}
impl Experts {
    pub fn expert(&self, e: u64) -> View {
        assert!(e < self.n_expert);
        View {
            t: self.t.clone(),
            row0: e * self.rows_per_expert,
            rows: self.rows_per_expert,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HcMixer {
    pub norm: View,   // [D*HC] gamma, gamma[i, s] = flat[i + 2048 s]
    pub down: View,   // 256 × 8192
    pub inject: View, // 4 × 8192
    pub up: View,     // 8192 × 256
}

#[derive(Debug, Clone)]
pub struct Moe {
    pub router: View,      // 256 × 2048 F32
    pub gate: Experts,     // 256 × 512 × 2048
    pub up: Experts,       // 256 × 512 × 2048
    pub down: Experts,     // 256 × 2048 × 512
    pub sh_gate_inp: View, // 1 × 2048
    pub sh_gate: View,     // 512 × 2048
    pub sh_up: View,       // 512 × 2048
    pub sh_down: View,     // 2048 × 512
}

#[derive(Debug, Clone)]
pub struct Gdn {
    pub q: View,       // 2048 × 2048
    pub k: View,       // 2048 × 2048
    pub v: View,       // 4096 × 2048
    pub qkv: View,     // the three above, contiguous (8192 rows)
    pub z: View,       // 4096 × 2048 output gate
    pub beta: View,    // 32 × 2048
    pub alpha: View,   // 32 × 2048
    pub conv1d: View,  // [4, 8192]: w[k, ch] = flat[k + 4 ch]
    pub dt_bias: View, // [32]
    pub a: View,       // [32] = -exp(A_log)
    pub norm: View,    // [128]
    pub out: View,     // 2048 × 4096
}

#[derive(Debug, Clone)]
pub struct Attn {
    pub q_gate: View, // 8192 × 2048, interleaved per head (see module doc)
    pub k: View,      // 512 × 2048
    pub v: View,      // 512 × 2048
    pub out: View,    // 2048 × 4096
    pub q_norm: View, // [256]
    pub k_norm: View, // [256]
    pub idx_q: View,  // 512 × 2048 BF16
    pub idx_k: View,  // 128 × 2048 BF16
    pub idx_q_norm: View,
    pub idx_k_norm: View,
}
impl Attn {
    pub fn q_head(&self, h: u64) -> View {
        self.q_gate.sub(512 * h, 256)
    }
    pub fn gate_head(&self, h: u64) -> View {
        self.q_gate.sub(512 * h + 256, 256)
    }
}

#[derive(Debug, Clone)]
pub enum Mixer {
    Gdn(Gdn),
    Attn(Attn),
}

#[derive(Debug, Clone)]
pub struct Ple {
    pub key: View,        // 8192 × 2048 BF16
    pub value: View,      // 2048 × 2048 BF16
    pub norm_key: View,   // [8192]
    pub norm_query: View, // [8192]
    pub norm_conv: View,  // [8192]
    pub conv1d: View,     // [4, 8192] F16
}

#[derive(Debug, Clone)]
pub struct Layer {
    pub il: usize,
    pub hc_attn: HcMixer,
    pub hc_ffn: HcMixer,
    pub mixer: Mixer,
    pub moe: Moe,
    pub ple: Option<Ple>,
}

#[derive(Debug, Clone)]
pub struct Mtp {
    pub layer: Layer, // block 40 trunk-like parts (attention mixer + MoE)
    pub eh_proj: View,
    pub enorm: View,
    pub hnorm: View,
    pub head_norm: View,
    pub head_down: View,
    pub head_up: View,
}

pub struct Weights {
    pub model: Model,
    pub layout: verify::Layout,
    pub cfg: Config,
    pub token_embd: View,
    pub ple_table: View, // Selected host table in shard 2.
    pub ngram: ngram::Table,
    pub out_hc_norm: View,
    pub out_hc_down: View,
    pub out_hc_up: View,
    pub output: View,
    pub layers: Vec<Layer>,
    pub mtp: Mtp,
}
