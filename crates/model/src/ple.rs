//! PLE (per-layer n-gram embedding) row lookup on the host — port of
//! `llm_graph_input_qwen4exp_ple::set_input` and `build_inp_ple` (llama.cpp src/models/qwen4exp.cpp, MIT).
//!
//! Per position: context c0 = token (or the image token for embedding positions), c1/c2 = the two previous
//! tokens of the sequence. A missing predecessor (before the start) or an EOS (`ple_eos`, 248044) cuts the
//! window: that slot and every older slot read as EOS. The token's own EOS does not cut its context.
//! Hash: mixed2 = c0*m0 ^ c1*m1 (bigram heads 0..7), mixed3 = mixed2 ^ c2*m2 (trigram heads 8..15),
//! row[h] = mixed % vocab[h] + offset[h] (u64 wrapping multiply).

use crate::{Config, Weights};

mod gather;
pub use gather::{WIDTH, prompt_into, window_into};

pub const N_HEADS: usize = 16;
const GROUP: usize = N_HEADS / 2;

/// Row indices into `per_layer_token_embd` for one position. `prev[0]` = token at p-1, `prev[1]` = p-2;
/// `None` = before the sequence start.
pub fn rows(cfg: &Config, tok: u32, prev: [Option<u32>; 2]) -> [u64; N_HEADS] {
    let mut out = [0; N_HEADS];
    for (group, mixed) in mixes(cfg, tok, prev).into_iter().enumerate() {
        out[group * GROUP..][..GROUP].copy_from_slice(&group_rows(cfg, group, mixed));
    }
    out
}

// Each mixed word fully determines its eight heads for a given model.
fn mixes(cfg: &Config, tok: u32, prev: [Option<u32>; 2]) -> [u64; 2] {
    let eos = cfg.ple_eos as u64;
    let mut ctx = [tok as u64, 0, 0];
    let mut cut = false;
    for s in 1..3 {
        let t = if cut { None } else { prev[s - 1] };
        cut = cut || t.is_none() || t == Some(cfg.ple_eos);
        ctx[s] = if cut { eos } else { t.unwrap() as u64 };
    }
    let m = &cfg.ple_multipliers;
    let bigram = ctx[0].wrapping_mul(m[0]) ^ ctx[1].wrapping_mul(m[1]);
    [bigram, bigram ^ ctx[2].wrapping_mul(m[2])]
}

fn group_rows(cfg: &Config, group: usize, mixed: u64) -> [u64; GROUP] {
    std::array::from_fn(|i| {
        let h = GROUP * group + i;
        mixed % cfg.ple_head_vocab[h] + cfg.ple_head_offsets[h]
    })
}

/// Row indices for every position of a token sequence that starts at the sequence start.
pub fn rows_for_sequence(cfg: &Config, toks: &[u32]) -> Vec<[u64; N_HEADS]> {
    (0..toks.len())
        .map(|p| {
            let prev = [
                p.checked_sub(1).map(|i| toks[i]),
                p.checked_sub(2).map(|i| toks[i]),
            ];
            rows(cfg, toks[p], prev)
        })
        .collect()
}

/// The gathered embedding of one position: 16 heads × 128 = 2048 floats, head-major (`emb[128 h + j]`).
pub fn embedding(w: &Weights, rows: &[u64; N_HEADS]) -> Vec<f32> {
    let d = w.cfg.ple_dim;
    let mut out = vec![0.0f32; N_HEADS * d];
    embedding_into(w, rows, &mut out);
    out
}

/// Zero-allocation version of [`embedding`], writing `N_HEADS * ple_dim` floats into `out`.
pub fn embedding_into(w: &Weights, rows: &[u64; N_HEADS], out: &mut [f32]) {
    let d = w.cfg.ple_dim;
    assert_eq!(out.len(), N_HEADS * d);
    for (h, &r) in rows.iter().enumerate() {
        w.ple_table
            .dequant_rows_into(&w.model, r, 1, &mut out[h * d..(h + 1) * d]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn cfg() -> Config {
        Config {
            n_embd: 2048,
            n_layer: 40,
            n_layer_total: 41,
            n_head: 16,
            n_head_kv: 2,
            head_dim: 256,
            rope_dims: 64,
            rope_sections: [11, 11, 10, 0],
            rope_freq_base: 1e7,
            rms_eps: 1e-6,
            n_expert: 256,
            n_expert_used: 8,
            expert_ff: 512,
            shared_ff: 512,
            ssm_conv_kernel: 4,
            ssm_state: 128,
            ssm_groups: 16,
            ssm_dt_rank: 32,
            ssm_inner: 4096,
            hc: 4,
            hc_rank: 256,
            idx_heads: 4,
            idx_head_dim: 128,
            idx_top_k: 2048,
            compress_ratio: 4,
            recurrent: vec![],
            ple_layer: 1,
            ple_ngram: 3,
            ple_heads_per_ngram: 8,
            ple_conv_kernel: 4,
            ple_dim: 128,
            ple_eos: 248044,
            ple_image: 248056,
            ple_multipliers: vec![23703573157769, 20109073645365, 8052911324071],
            ple_head_offsets: vec![
                0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960,
                90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
            ],
            ple_head_vocab: vec![
                10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
            ],
            vocab: 248320,
            eos: 248046,
            pad: 248044,
            context_train: 1 << 20,
        }
    }

    #[test]
    fn window_reset_rules() {
        let c = cfg();
        let e = c.ple_eos;
        // start of sequence == predecessors are EOS
        assert_eq!(rows(&c, 5, [None, None]), rows(&c, 5, [Some(e), Some(e)]));
        // EOS at p-1 cuts p-2 too
        assert_eq!(
            rows(&c, 5, [Some(e), Some(77)]),
            rows(&c, 5, [Some(e), Some(e)])
        );
        // EOS at p-2 only affects slot 2
        assert_eq!(
            rows(&c, 5, [Some(9), Some(e)]),
            rows(&c, 5, [Some(9), None])
        );
        // the token's own EOS does not cut: c1/c2 still used
        assert_ne!(rows(&c, e, [Some(9), Some(8)]), rows(&c, e, [None, None]));
        // bigram heads ignore p-2
        let a = rows(&c, 5, [Some(9), Some(1)]);
        let b = rows(&c, 5, [Some(9), Some(2)]);
        assert_eq!(a[..8], b[..8]);
        assert_ne!(a[8..], b[8..]);
        // rows stay inside their head's slice of the table
        for h in 0..16 {
            assert!(
                a[h] >= c.ple_head_offsets[h] && a[h] < c.ple_head_offsets[h] + c.ple_head_vocab[h]
            );
        }
        assert!(c.ple_head_offsets[15] + c.ple_head_vocab[15] <= 160003584);
    }
}
