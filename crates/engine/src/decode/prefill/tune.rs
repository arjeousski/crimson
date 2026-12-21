//! KT2/KT3. Compare GEMM, sort, fused expert and GDN variants in a complete serving chunk, using the same
//! decoder, token positions, PLE rows and cache format. No timed readbacks.
use super::{Decoder, gemm};
use crate::weights::load;
use gpu::Gpu;

#[test]
#[ignore = "needs the GPU"]
fn chunk_ab() {
    if !crate::gpu_test_room() {
        return;
    }
    compare(Trial::Gemm);
}

/// Same 32-lane reductions and eight state rows per wave. Measure only how
/// the 16 waves of a value head are grouped on the card.
#[test]
#[ignore = "needs the GPU"]
fn gdn_ab() {
    if !crate::gpu_test_room() {
        return;
    }
    compare(Trial::Gdn);
}

#[test]
#[ignore = "needs the GPU"]
fn sort_ab() {
    if !crate::gpu_test_room() {
        return;
    }
    compare(Trial::Sort);
}

#[test]
#[ignore = "needs the GPU"]
fn gu_ab() {
    if !crate::gpu_test_room() {
        return;
    }
    compare(Trial::Gu);
}

#[derive(Clone, Copy, PartialEq)]
enum Trial {
    Gemm,
    Gdn,
    Sort,
    Gu,
}

impl Trial {
    fn swap(self, pf: &mut super::Prefill, candidate: &mut (gpu::Kernel, u32)) {
        match self {
            Self::Sort => std::mem::swap(&mut pf.sort, &mut candidate.0),
            Self::Gdn => std::mem::swap(&mut pf.delta, candidate),
            Self::Gu => std::mem::swap(pf.exp_gu.as_mut().expect("use fused gate/up"), candidate),
            Self::Gemm => unreachable!(),
        }
    }
}

fn compare(trial: Trial) {
    const N: usize = 2048;
    let weights = model::Weights::open(gguf::locate::model_path()).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&weights.model).unwrap();
    let tokens = tok.encode(&gguf::locate::prompt("long"), true);
    let ids = &tokens[..N];
    let ple: Vec<_> = model::ple::rows_for_sequence(&weights.cfg, ids)
        .iter()
        .flat_map(|r| model::ple::embedding(&weights, r))
        .collect();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &weights.model, 1 << 30).unwrap();
    let mut dec = Decoder::with_kv(
        &g,
        &dw,
        131072,
        weights.cfg.rms_eps,
        weights.cfg.rope_freq_base as f32,
        false,
        true,
    )
    .unwrap();
    dec.prefill_alloc().unwrap();
    dec.set_span(true).unwrap();
    let forms = [gemm::Form::default(), gemm::Form::from_env()];
    let mut variants = vec![];
    let (label, sizes, name, shader): (_, &[u32], _, _) = match trial {
        Trial::Gdn => (
            "GDN",
            &[32, 64, 256, 512],
            "pf_gdn_delta",
            gpu::kernels::XP_PF_GDN_DELTA,
        ),
        Trial::Sort => (
            "SORT",
            &[256, 512, 1024],
            "pf_moe_sort",
            gpu::kernels::XP_PF_MOE_SORT,
        ),
        Trial::Gu => (
            "GU",
            &[64, 128],
            "gemm_expgu_iq4_xs",
            gpu::kernels::XP_GEMM_EXPGU_IQ4_XS,
        ),
        Trial::Gemm => ("", &[], "", &[][..]),
    };
    let skip = std::env::var(format!("{label}_WG_SKIP")).unwrap_or_default();
    for &wg in sizes {
        if skip.split(',').any(|w| w == wg.to_string()) {
            continue;
        }
        let kernel = g.kernel(name, shader, 32, &[wg]).unwrap();
        let groups = match trial {
            Trial::Gdn => 512 / wg,
            Trial::Gu => super::FF / (wg / 4),
            Trial::Sort => {
                sort::check(&g, &kernel);
                1
            }
            Trial::Gemm => unreachable!(),
        };
        variants.push((wg, (kernel, groups)));
    }
    let count = if trial == Trial::Gemm {
        2
    } else {
        1 + variants.len()
    };
    assert!(count >= 2, "no variants left");
    let mut reference = Vec::new();
    for round in 0..=8 {
        let mut us = vec![0.0; count];
        for j in 0..count {
            let i = if round % 2 == 0 { j } else { count - 1 - j };
            dec.reset().unwrap();
            let pf = dec.pf.as_mut().unwrap();
            assert!(!pf.gemm.split, "use PF_F16=1");
            if trial == Trial::Gemm {
                pf.gemm.form.set(forms[i]);
            } else if i > 0 {
                trial.swap(pf, &mut variants[i - 1].1);
            }
            us[i] = dec.prefill(ids, 0, &ple, true).unwrap().unwrap().total_us;
            if trial != Trial::Gemm && i > 0 {
                trial.swap(dec.pf.as_mut().unwrap(), &mut variants[i - 1].1);
            }
            if round == 0 {
                // All h_nextn rows occupy one contiguous range (prefill_residual).
                let pf = dec.pf.as_ref().unwrap();
                assert_eq!(dec.pf_last.0 as usize, N);
                let mut bytes = vec![0; N * 8192 * 4];
                g.download(&pf.buf, dec.pf_last.1 - pf.buf.addr, &mut bytes)
                    .unwrap();
                assert!(bytes.iter().any(|&v| v != 0));
                if i == 0 {
                    reference = bytes;
                } else {
                    assert!(bytes == reference, "full chunk residual bits differ");
                }
            }
        }
        if round > 0 && trial != Trial::Gemm {
            for (i, (wg, _)) in variants.iter().enumerate() {
                println!("{label} {wg} {round} {:.3} {:.3}", us[0], us[i + 1]);
            }
        } else if round > 0 {
            println!("CHUNK {round} {:.3} {:.3}", us[0], us[1]);
        }
    }
    for (_, (kernel, _)) in variants {
        g.destroy_kernel(kernel);
    }
    dec.destroy();
    dw.free(&g);
}

mod quality;
mod sort;
