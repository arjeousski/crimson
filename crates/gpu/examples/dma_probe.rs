//! XT7 stage-1 DMA bandwidth probe: effective host→device GB/s vs copy size and copies per
//! command buffer, from Heap::Host (GTT — where spilled experts live today) and Heap::Bar
//! (the 1 GiB VRAM aperture), measured on the compute queue via run_reusable — the exact
//! path ensure() uses for expert-miss DMAs. Also simulates a typical miss run (~6 MiB in n
//! copies) to size the coalescing win that Avalon's "higher batch sizes for transfers" implies.
//! `cargo run -p gpu --release --example dma_probe`
use gpu::{Gpu, Heap};
use std::time::Instant;

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;

fn median_ms(ts: &mut [f64]) -> f64 {
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts[ts.len() / 2]
}

fn main() {
    let g = Gpu::new().expect("Gpu::new");
    println!("gpu: {} (queue family {})", g.name, g.queue_family);

    const SRC: u64 = 512 * MIB;
    let host_src = g.buffer(Heap::Host, SRC).expect("host src buffer");
    let dst = g.buffer(Heap::Device, SRC).expect("device dst buffer");
    // CPU-touch the GTT source so its pages are resident before timing.
    unsafe {
        let p = host_src.mapped().expect("host mapped");
        std::slice::from_raw_parts_mut(p, SRC as usize).fill(0x5au8);
    }
    let bar_src = g.buffer(Heap::Bar, 256 * MIB);
    if let Ok(b) = &bar_src {
        g.once(|r| r.fill(b, 0, 256 * MIB, 0xa5a5_5aa5))
            .expect("bar fill");
    }
    println!(
        "host src: Heap::Host {:>3} MiB | bar src: {}",
        SRC / MIB,
        if bar_src.is_ok() {
            "256 MiB"
        } else {
            "unavailable"
        }
    );

    let rc = g.reusable().expect("reusable");

    // Warmup both source paths.
    for _ in 0..5 {
        g.run_reusable(&rc, |r| {
            r.copy(&host_src, 0, &dst, 0, 4 * MIB);
            r.barrier();
        })
        .unwrap();
        if let Ok(b) = &bar_src {
            g.run_reusable(&rc, |r| {
                r.copy(b, 0, &dst, 0, 4 * MIB);
                r.barrier();
            })
            .unwrap();
        }
    }

    // ---- sweep: fixed total per command buffer, varying copy size ----
    let total = 32 * MIB;
    println!("\n== bandwidth vs copy size — 32 MiB total per command buffer ==");
    println!("--- Heap::Host (GTT) -> Heap::Device, compute queue (run_reusable) ---");
    println!("copy_KiB\tn_copies\tmedian_ms\tGB/s");
    for &ki in &[64u64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768] {
        let sz = ki * KIB;
        let n = (total / sz) as usize;
        let mut ts = Vec::new();
        for _ in 0..15 {
            let t0 = Instant::now();
            g.run_reusable(&rc, |r| {
                for i in 0..n {
                    r.copy(&host_src, (i as u64) * sz, &dst, (i as u64) * sz, sz);
                }
                r.barrier();
            })
            .expect("copy batch");
            ts.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let m = median_ms(&mut ts);
        println!("{ki}\t{n}\t{m:.3}\t{:.2}", total as f64 / (m / 1e3) / 1e9);
    }
    if let Ok(b) = &bar_src {
        println!("--- Heap::Bar -> Heap::Device, compute queue ---");
        println!("copy_KiB\tn_copies\tmedian_ms\tGB/s");
        for &ki in &[64u64, 256, 1024, 4096, 16384] {
            let sz = ki * KIB;
            let n = (total / sz) as usize;
            let mut ts = Vec::new();
            for _ in 0..15 {
                let t0 = Instant::now();
                g.run_reusable(&rc, |r| {
                    for i in 0..n {
                        r.copy(b, (i as u64) * sz, &dst, (i as u64) * sz, sz);
                    }
                    r.barrier();
                })
                .expect("copy batch");
                ts.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let m = median_ms(&mut ts);
            println!("{ki}\t{n}\t{m:.3}\t{:.2}", total as f64 / (m / 1e3) / 1e9);
        }
    }

    // ---- coalescing simulation: a typical miss run in n copies ----
    println!(
        "\n== coalescing sim — 6 MiB total (typical ensure() miss run is ~5.8 MiB), Heap::Host -> Device =="
    );
    println!("n_copies\tcopy_KiB\tmedian_ms\tGB/s");
    let run_total = 6 * MIB;
    for &n in &[1usize, 2, 3, 4, 6, 8, 12, 16, 24, 32] {
        let sz = run_total / n as u64;
        let mut ts = Vec::new();
        for _ in 0..30 {
            let t0 = Instant::now();
            g.run_reusable(&rc, |r| {
                for i in 0..n {
                    r.copy(&host_src, (i as u64) * sz, &dst, (i as u64) * sz, sz);
                }
                r.barrier();
            })
            .expect("copy batch");
            ts.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let m = median_ms(&mut ts);
        println!(
            "{n}\t{}\t{m:.3}\t{:.2}",
            sz / KIB,
            run_total as f64 / (m / 1e3) / 1e9
        );
    }

    // ---- queue comparison: compute queue (run_reusable, ensure()'s path) vs dma_queue ----
    println!("\n== queue comparison — 32 MiB total per submission, Heap::Host -> Device ==");
    println!("copy_KiB\tn\tcompute_ms\tcompute_GB/s\tdma_ms\tdma_GB/s");
    let sem = g.timeline_semaphore(0).expect("timeline semaphore");
    let mut val = 0u64;
    for &ki in &[512u64, 4096, 32768] {
        let sz = ki * KIB;
        let n = (total / sz) as usize;
        let mut ts_c = Vec::new();
        for _ in 0..15 {
            let t0 = Instant::now();
            g.run_reusable(&rc, |r| {
                for i in 0..n {
                    r.copy(&host_src, (i as u64) * sz, &dst, (i as u64) * sz, sz);
                }
                r.barrier();
            })
            .expect("compute batch");
            ts_c.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let mut ts_d = Vec::new();
        for _ in 0..15 {
            let t0 = Instant::now();
            let mut r = g.record(false).expect("record");
            for i in 0..n {
                r.copy(&host_src, (i as u64) * sz, &dst, (i as u64) * sz, sz);
            }
            r.barrier();
            let c = r.finish().expect("finish");
            val += 1;
            g.submit_async(&c, true, None, Some((sem, val)))
                .expect("submit_async dma");
            g.wait_semaphore(sem, val).expect("wait_semaphore");
            ts_d.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let mc = median_ms(&mut ts_c);
        let md = median_ms(&mut ts_d);
        println!(
            "{ki}\t{n}\t{mc:.3}\t{:.2}\t{md:.3}\t{:.2}",
            total as f64 / (mc / 1e3) / 1e9,
            total as f64 / (md / 1e3) / 1e9
        );
    }
    g.destroy_semaphore(sem);

    // ---- single-copy latency via once() (record + submit + fence included) ----
    println!("\n== single copy via once() (per-call overhead included) ==");
    println!("copy_MiB\tmedian_ms\tGB/s");
    for &mi in &[0.0625f64, 0.25, 1.0, 4.0, 16.0, 64.0] {
        let sz = (mi * MIB as f64) as u64;
        let mut ts = Vec::new();
        for _ in 0..9 {
            let t0 = Instant::now();
            g.once(|r| {
                r.copy(&host_src, 0, &dst, 0, sz);
            })
            .expect("once copy");
            ts.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let m = median_ms(&mut ts);
        println!("{mi}\t{m:.3}\t{:.2}", sz as f64 / (m / 1e3) / 1e9);
    }

    println!("\n== done ==");
    g.destroy_reusable(rc);
    g.free(host_src);
    g.free(dst);
    if let Ok(b) = bar_src {
        g.free(b);
    }
}
