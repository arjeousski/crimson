//! Dequantisation of the ggml block formats present in the model:
//! F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL.
//!
//! Every function mirrors the scalar reference in llama.cpp `ggml/src/ggml-quants.c`
//! (`dequantize_row_*`), operation for operation, so results are bit-identical
//! (verified against `ggml_get_type_traits(t)->to_float` in `tests/vs_ggml.rs`).

use gguf::GgmlType;

pub const QK_K: usize = 256;

/// Non-linear 4-bit grid shared by IQ4_NL and IQ4_XS (`kvalues_iq4nl` in ggml-common.h).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Exact IEEE half → single conversion (same result as `GGML_FP16_TO_FP32`).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if man == 0 => sign,
        0 => {
            // subnormal: normalise
            let shift = man.leading_zeros() - 21; // man has at most 10 significant bits
            let man = (man << shift) & 0x3ff;
            let exp = 127 - 15 + 1 - shift;
            sign | (exp << 23) | (man << 13)
        }
        31 => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

#[inline]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[inline]
fn rd16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Q8_0 block: f16 d, 32 × i8.
pub fn deq_q8_0(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(34).zip(y.chunks_exact_mut(32)) {
        let d = f16_to_f32(rd16(blk, 0));
        for j in 0..32 {
            out[j] = (blk[2 + j] as i8) as f32 * d;
        }
    }
}

/// Q4_K block (144 B): f16 d, f16 dmin, 12 B packed 6-bit scales/mins, 128 B nibbles.
pub fn deq_q4_k(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(144).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(rd16(blk, 0));
        let min = f16_to_f32(rd16(blk, 2));
        let scales = &blk[4..16];
        let q = &blk[16..144];
        for j in 0..4 {
            let (sc, m) = get_scale_min_k4(2 * j, scales);
            let (d1, m1) = (d * sc as f32, min * m as f32);
            let (sc, m) = get_scale_min_k4(2 * j + 1, scales);
            let (d2, m2) = (d * sc as f32, min * m as f32);
            let qq = &q[32 * j..32 * j + 32];
            let o = &mut out[64 * j..64 * j + 64];
            for l in 0..32 {
                o[l] = d1 * (qq[l] & 0xf) as f32 - m1;
                o[32 + l] = d2 * (qq[l] >> 4) as f32 - m2;
            }
        }
    }
}

/// Q5_K block (176 B): f16 d, f16 dmin, 12 B scales, 32 B high bits, 128 B nibbles.
pub fn deq_q5_k(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(176).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(rd16(blk, 0));
        let min = f16_to_f32(rd16(blk, 2));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let ql = &blk[48..176];
        let (mut u1, mut u2) = (1u8, 2u8);
        for j in 0..4 {
            let (sc, m) = get_scale_min_k4(2 * j, scales);
            let (d1, m1) = (d * sc as f32, min * m as f32);
            let (sc, m) = get_scale_min_k4(2 * j + 1, scales);
            let (d2, m2) = (d * sc as f32, min * m as f32);
            let q = &ql[32 * j..32 * j + 32];
            let o = &mut out[64 * j..64 * j + 64];
            for l in 0..32 {
                let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                o[l] = d1 * ((q[l] & 0xf) + h1) as f32 - m1;
                o[32 + l] = d2 * ((q[l] >> 4) + h2) as f32 - m2;
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

/// Q6_K block (210 B): 128 B low nibbles, 64 B high 2-bit pairs, 16 × i8 scales, f16 d (at the end).
pub fn deq_q6_k(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(210).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(rd16(blk, 208));
        for n in 0..2 {
            let ql = &blk[64 * n..64 * n + 64];
            let qh = &blk[128 + 32 * n..128 + 32 * n + 32];
            let sc = &blk[192 + 8 * n..192 + 8 * n + 8];
            let o = &mut out[128 * n..128 * n + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i8 - 32;
                let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                o[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                o[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                o[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                o[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

/// IQ4_NL block (18 B): f16 d, 16 B nibbles; first 16 outputs from low nibbles, next 16 from high.
pub fn deq_iq4_nl(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(18).zip(y.chunks_exact_mut(32)) {
        let d = f16_to_f32(rd16(blk, 0));
        for j in 0..16 {
            out[j] = d * KVALUES_IQ4NL[(blk[2 + j] & 0xf) as usize] as f32;
            out[j + 16] = d * KVALUES_IQ4NL[(blk[2 + j] >> 4) as usize] as f32;
        }
    }
}

/// IQ4_XS block (136 B): f16 d, u16 scales_h, 4 B scales_l, 128 B nibbles; 8 sub-blocks of 32 with 6-bit scales.
pub fn deq_iq4_xs(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(136).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(rd16(blk, 0));
        let scales_h = rd16(blk, 2);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * (ls - 32) as f32;
            let q = &qs[16 * ib..16 * ib + 16];
            let o = &mut out[32 * ib..32 * ib + 32];
            for j in 0..16 {
                o[j] = dl * KVALUES_IQ4NL[(q[j] & 0xf) as usize] as f32;
                o[j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
            }
        }
    }
}

/// Dequantise `y.len()` elements of type `ty` from `b`. `y.len()` must be a multiple of the block size and
/// `b` must hold exactly those blocks.
pub fn dequantize(ty: GgmlType, b: &[u8], y: &mut [f32]) {
    let n = y.len() as u64;
    assert_eq!(
        n % ty.block_size(),
        0,
        "{ty}: {n} not a multiple of the block size"
    );
    assert_eq!(
        b.len() as u64,
        ty.row_bytes(n),
        "{ty}: byte length mismatch"
    );
    match ty {
        GgmlType::F32 => {
            for (o, c) in y.iter_mut().zip(b.chunks_exact(4)) {
                *o = f32::from_le_bytes(c.try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            for (o, c) in y.iter_mut().zip(b.chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgmlType::BF16 => {
            for (o, c) in y.iter_mut().zip(b.chunks_exact(2)) {
                *o = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgmlType::Q8_0 => deq_q8_0(b, y),
        GgmlType::Q4_K => deq_q4_k(b, y),
        GgmlType::Q5_K => deq_q5_k(b, y),
        GgmlType::Q6_K => deq_q6_k(b, y),
        GgmlType::IQ4_NL => deq_iq4_nl(b, y),
        GgmlType::IQ4_XS => deq_iq4_xs(b, y),
        t => panic!("dequantize: type {t} is not used by this model"),
    }
}

/// Convenience: dequantise rows `[r0, r0 + n)` of a model tensor.
pub fn dequantize_rows(m: &gguf::Model, t: &gguf::TensorInfo, r0: u64, n: u64) -> Vec<f32> {
    let mut y = vec![0f32; (t.row_len() * n) as usize];
    dequantize_rows_into(m, t, r0, n, &mut y);
    y
}

pub fn dequantize_rows_into(
    m: &gguf::Model,
    t: &gguf::TensorInfo,
    r0: u64,
    n: u64,
    out: &mut [f32],
) {
    assert_eq!(out.len(), (t.row_len() * n) as usize);
    dequantize(t.ty, m.rows(t, r0, n), out);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn half_conversion_all_values() {
        // compare against a straightforward formula for every finite half
        for h in 0u16..=0xffff {
            let e = (h >> 10) & 0x1f;
            let m = (h & 0x3ff) as f64;
            let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
            let v = f16_to_f32(h);
            if e == 31 {
                assert!(if m == 0.0 {
                    v.is_infinite()
                } else {
                    v.is_nan()
                });
                continue;
            }
            let want = if e == 0 {
                s * m * 2f64.powi(-24)
            } else {
                s * (1.0 + m / 1024.0) * 2f64.powi(e as i32 - 15)
            };
            assert_eq!(v as f64, want, "h={h:#06x}");
            assert_eq!(v.is_sign_negative(), s < 0.0);
        }
    }
}
