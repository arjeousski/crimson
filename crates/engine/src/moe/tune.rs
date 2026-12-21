//! Test-only decode routing. Keep all previously recorded pipelines alive.
use super::*;

#[derive(Default)]
pub(super) struct Routes {
    kernels: [Option<Kernel>; 2],
    active: Option<usize>,
}

impl Routes {
    pub(super) fn new(gpu: &Gpu) -> Result<Self> {
        let mut routes = Self::default();
        if let Ok(name) = std::env::var("MOE_GRID") {
            routes.select(gpu, &name)?;
        }
        Ok(routes)
    }

    fn select(&mut self, gpu: &Gpu, name: &str) -> Result<()> {
        let index = match name {
            "base" => {
                self.active = None;
                return Ok(());
            }
            "r1" => 0,
            "r2" => 1,
            _ => return Err(gpu::Error::Shader("MOE_GRID expects base, r1 or r2".into())),
        };
        if self.kernels[index].is_none() {
            self.kernels[index] =
                Some(gpu.kernel("moe_route", kernels::XP_ROUTE_GRID, 32, &[index as u32 + 1])?);
        }
        self.active = Some(index);
        Ok(())
    }

    pub(super) fn current<'a>(&'a self, original: &'a Kernel) -> &'a Kernel {
        self.active
            .and_then(|i| self.kernels[i].as_ref())
            .unwrap_or(original)
    }

    pub(super) fn destroy(self, gpu: &Gpu) {
        for k in self.kernels.into_iter().flatten() {
            gpu.destroy_kernel(k);
        }
    }
}

impl MoeKernels {
    pub(crate) fn select_route(&mut self, gpu: &Gpu, name: &str) -> Result<()> {
        self.trials.select(gpu, name)
    }
}

#[test]
#[ignore = "needs the GPU"]
fn route_bits() {
    if !crate::gpu_test_room() {
        return;
    }
    // All equal, repeated maxima within/across waves, monotone, skewed and random inputs.
    const ROWS: usize = 256;
    let mut seed = 17u32;
    let logits: Vec<f32> = (0..ROWS * 256)
        .map(|p| {
            let i = (p % 256) as f32;
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            match p / 256 {
                0 => 0.0,
                1 => i % 32.0,
                2 => -i,
                3 => i,
                4 => {
                    if p % 256 == 255 {
                        1000.0
                    } else {
                        -1000.0
                    }
                }
                5 => {
                    if p % 256 < 32 {
                        4.0
                    } else {
                        1.0
                    }
                }
                6..=127 => (seed >> 28) as f32,
                _ => (seed >> 8) as f32 / 1048576.0 - 8.0,
            }
        })
        .collect();
    let shapes = std::env::var("DECODE_GRIDS").unwrap_or_else(|_| "r1,r2".into());
    let g = Gpu::new().unwrap();
    let mut route = MoeKernels::new(&g).unwrap();
    let input = g
        .buffer(gpu::Heap::Device, (logits.len() * 4) as u64)
        .unwrap();
    let len = (ROWS * 8 * 8) as u64;
    let output = g.buffer(gpu::Heap::Device, len).unwrap();
    let mut st = gpu::Staging::new(&g, 1 << 20).unwrap();
    let bytes: Vec<_> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
    g.upload(&mut st, &input, 0, &bytes).unwrap();
    st.flush(&g).unwrap();
    let mut reference = Vec::new();
    for shape in std::iter::once("base").chain(shapes.split(',')) {
        route.select_route(&g, shape).unwrap();
        let mut r = g.record(false).unwrap();
        r.fill(&output, 0, len, u32::MAX);
        r.barrier();
        r.dispatch(
            route.trials.current(&route.route),
            [ROWS as u32, 1, 1],
            &RouteArgs {
                logits: input.addr,
                ids: output.addr,
                wts: output.addr + len / 2,
            },
        );
        r.barrier_host();
        g.run(&r.finish().unwrap()).unwrap();
        let mut data = vec![0u8; len as usize];
        g.download(&output, 0, &mut data).unwrap();
        if shape != "base" {
            assert!(reference == data, "router ids or weights differ at {shape}");
            continue;
        }
        let words: Vec<_> = data
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        for (row, v) in logits.chunks_exact(256).enumerate() {
            let mut ids: Vec<usize> = (0..256).collect();
            ids.sort_by(|&a, &b| v[b].total_cmp(&v[a]).then(a.cmp(&b)));
            let exp = |i: usize| (v[i] as f64 - v[ids[0]] as f64).exp();
            let sum: f64 = ids[..8].iter().map(|&i| exp(i)).sum();
            for (j, &i) in ids[..8].iter().enumerate() {
                let idx = row * 8 + j;
                assert_eq!(words[idx] as usize, i);
                let actual = f32::from_bits(words[ROWS * 8 + idx]);
                assert!((actual as f64 - exp(i) / sum).abs() < 2e-6);
            }
        }
        reference = data;
    }
    println!("\nROUTE_BITS {ROWS} {shapes}");
    st.destroy(&g);
    g.free(input);
    g.free(output);
    route.destroy(&g);
}
