//! Bit-exact comparison with ggml's own dequantisers (`ggml_get_type_traits(t)->to_float`) from the
//! CPU-only reference build (`gguf::locate::reference_build`). Skipped if the library or the model is absent.
use gguf::{GgmlType, Model};
use std::ffi::{c_char, c_void};

#[repr(C)]
struct TypeTraits {
    type_name: *const c_char,
    blck_size: i64,
    blck_size_interleave: i64,
    type_size: usize,
    is_quantized: bool,
    to_float: Option<unsafe extern "C" fn(*const c_void, *mut f32, i64)>,
    from_float_ref: *const c_void,
}

#[test]
fn every_tensor_type_bit_exact() {
    let lib_path = gguf::locate::reference_build().join("bin/libggml-base.so");
    let model_path = gguf::locate::model_path();
    if !lib_path.exists() || !model_path.exists() {
        return eprintln!("reference library or model absent, skipped");
    }
    let lib = unsafe { libloading::Library::new(&lib_path).unwrap() };
    let traits: libloading::Symbol<unsafe extern "C" fn(i32) -> *const TypeTraits> =
        unsafe { lib.get(b"ggml_get_type_traits\0").unwrap() };
    let m = Model::open(&model_path).unwrap();

    let mut per_type: std::collections::BTreeMap<&str, (usize, usize)> = Default::default();
    for t in m.tensors() {
        // every tensor, 3 row ranges each (start, middle, end), up to 4 rows per range
        let e = per_type.entry(t.ty.name()).or_default();
        e.0 += 1;
        let rows = t.n_rows();
        let n = rows.min(4);
        for r0 in [0, rows / 2 - n / 2, rows - n] {
            let got = quant::dequantize_rows(&m, t, r0, n);
            let tr = unsafe { &*traits(t.ty.id() as i32) };
            let mut want = vec![0f32; got.len()];
            match tr.to_float {
                Some(f) => unsafe {
                    f(
                        m.rows(t, r0, n).as_ptr() as *const c_void,
                        want.as_mut_ptr(),
                        want.len() as i64,
                    )
                },
                None => {
                    assert_eq!(t.ty, GgmlType::F32);
                    for (o, c) in want.iter_mut().zip(m.rows(t, r0, n).chunks_exact(4)) {
                        *o = f32::from_le_bytes(c.try_into().unwrap());
                    }
                }
            }
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!(
                    a.to_bits() == b.to_bits(),
                    "{} rows {r0}+{n} elem {i}: ours {a} ggml {b}",
                    t.name
                );
            }
            e.1 += got.len();
        }
    }
    for (ty, (nt, ne)) in &per_type {
        eprintln!("{ty}: {nt} tensors, {ne} values bit-exact");
    }
    // IQ4_NL coverage: the hybrid model file carries no IQ4_NL tensor (its PLE
    // table is BF16 — see CENSUS_NGRAM), so verify the type synthetically
    // against ggml directly instead of waiving the coverage assert below.
    if !per_type.contains_key("IQ4_NL") {
        let tr = unsafe { &*traits(GgmlType::IQ4_NL.id() as i32) };
        let f = tr.to_float.expect("ggml IQ4_NL to_float");
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        let blocks: Vec<u8> = (0..32 * 18).map(|_| next()).collect();
        let mut got = vec![0f32; 32 * 32];
        quant::dequantize(GgmlType::IQ4_NL, &blocks, &mut got);
        let mut want = vec![0f32; 32 * 32];
        unsafe {
            f(
                blocks.as_ptr() as *const c_void,
                want.as_mut_ptr(),
                want.len() as i64,
            )
        };
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!(
                a.to_bits() == b.to_bits(),
                "synthetic IQ4_NL elem {i}: ours {a} ggml {b}"
            );
        }
        eprintln!("IQ4_NL: synthetic block check bit-exact (no IQ4_NL tensor in model file)");
        per_type.insert("IQ4_NL", (0, got.len()));
    }
    for ty in [
        "F32", "F16", "BF16", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "IQ4_NL",
    ] {
        assert!(per_type.contains_key(ty), "type {ty} not covered");
    }
}
