//! XT85-R6: the gate-ON victim-retry path (`MOE_PARK_VICTIM_RETRY=1`), which no other test
//! exercises — `session_edge park_refused` asserts the gate-OFF identity only, and
//! `victim_retry_on()`'s OnceLock prevents per-test toggling inside one process. This file is
//! its own test binary (fresh process); the env is set before any park.
//!
//! Scenario (review box XT85-R6): two shelf entries + a host-cap refusal → the live park ends
//! Parked (rescued), an `Evict { reason: "victim_retry" }` event exists, the keep-exempt entry
//! (the returning sequence — oldest on the shelf, so the first victim by age, exempt only
//! because resume passes `keep=Some(used)`) survives to be resumed, and the victim counters are
//! non-zero. Run under a GPU window with main unloaded, one test per process:
//! `cargo test -p engine --release --test victim_retry_gate -- --ignored --exact --nocapture`
//!
//! Third scenario (`victim_retry_trims_victim_before_evict`, XT85-trim): the planner's TRIM
//! decision — a victim carrying a protected header checkpoint below its length (the chunker
//! ends a chunk at each header and keeps that checkpoint), with a host-cap shortfall past the
//! total thinnable bytes (phase 1 cannot cover it) but within the trim contribution plus later
//! candidates' ceiling. Asserts `trimmed > 0` and the rescued park; the executor's
//! "shelf: trim" log line shows in --nocapture output as direct evidence.
//!
//! Two deviations from `session_edge`'s Rig, both forced by this 20 GiB card (7900 XT):
//! - the weight `reserve` mirrors serving (`engine_worker.rs`: `Budgets::compute(...)` →
//!   `reserve.max(budgets.total())`) so the replan leaves device headroom for the KV; a flat
//!   `1 << 30` fills the card with weights and the KV allocation is refused (why the never-run
//!   `park_refused` fails here at its `Decoder::with_vision`).
//! - `one("")` is panic-safe: `Tokenizer::encode("", true)` returns an empty vec (the first
//!   special-token pass drops the empty fragment), so `session_edge`'s `[0]` index would panic;
//!   that latent bug is why those ignored tests never ran anywhere.

use engine::decode::{Decoder, pf_max};
use engine::sample::SampleParams;
use engine::spec::{Config, Depth, Generated, ImageCells, Session, generate_in};
use engine::weights::{DeviceWeights, load};
use gpu::Gpu;

const CTX: u32 = 65536;

/// Minimal rig — the pieces of `session_edge.rs`'s Rig this scenario needs.
struct Rig {
    w: model::Weights,
    tok: tokenizer::Tokenizer,
    tpl: template::ChatTemplate,
    eog: [u32; 2],
}

impl Rig {
    fn new() -> Rig {
        let w = model::Weights::open(gguf::locate::model_path()).unwrap();
        let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
        let tpl = template::ChatTemplate::from_gguf(&w.model).unwrap();
        let one = |s: &str| tok.encode(s, true).first().copied().unwrap_or(0);
        let eog = [one(""), one("es")];
        Rig { w, tok, tpl, eog }
    }

    fn decoder<'g>(&self, g: &'g Gpu, dw: &DeviceWeights, q8: bool) -> Decoder<'g> {
        let c = &self.w.cfg;
        let hot = engine::attn::kv_hot(CTX, q8);
        Decoder::with_vision(
            g,
            dw,
            CTX,
            c.rms_eps,
            c.rope_freq_base as f32,
            false,
            q8,
            hot,
            false,
        )
        .unwrap()
    }

    fn chat(&self, user: &str) -> Vec<u32> {
        let msgs = serde_json::json!([{"role": "user", "content": user}]);
        let p = self
            .tpl
            .render(&template::normalize_messages(&msgs), None, None, true)
            .unwrap();
        self.tok.encode(&p, true)
    }

    /// Greedy, depth 2, prefill, a prompt checkpoint every chunk (as `Rig::go`).
    fn go(
        &self,
        dec: &mut Decoder,
        sess: &mut Session,
        ids: &[u32],
        n: usize,
        park: usize,
    ) -> Generated {
        self.go_gen(dec, sess, ids, n, park, 0)
    }

    /// `go` with a generation checkpoint every `ckpt_gen` tokens (0 = none): the tail
    /// checkpoints are what XT85-trim cuts from a shelved session's generated suffix.
    fn go_gen(
        &self,
        dec: &mut Decoder,
        sess: &mut Session,
        ids: &[u32],
        n: usize,
        park: usize,
        ckpt_gen: usize,
    ) -> Generated {
        let imgs: &[ImageCells] = &[];
        generate_in(
            &self.w,
            dec,
            sess,
            ids,
            None,
            Config {
                n,
                depth: Depth::fixed(2),
                suffix: None,
                images: imgs,
                params: SampleParams::greedy(),
                eog: &self.eog,
                tamper: None,
                first_logits: true,
                prompt_window: true,
                prefill: true,
                ckpt_every: pf_max() as usize,
                ckpt_gen,
                park,
                on_tokens: None,
                cancel: None,
                round_log: false,
            },
        )
        .unwrap()
    }
}

#[test]
#[ignore = "needs the GPU"]
fn victim_retry_rescues_live_park() {
    // Before any park: `victim_retry_on()` caches the env in a OnceLock on first call.
    unsafe { std::env::set_var("MOE_PARK_VICTIM_RETRY", "1") };

    let r = Rig::new();
    let long = gguf::locate::prompt("long.txt");
    // A returns later (keep-exempt); B is the cold victim. C's park payload (~12.5 KB/token,
    // measured) must exceed thinning B's unprotected checkpoints (~198 MB measured) so the
    // shortfall forces phase-2 eviction — while staying under B's droppable bytes (~370 MB) so
    // the rescue is not futile. long.txt is only 78 KB, so C comes from long250k.txt.
    let pa = r.chat(&long.chars().take(9_000).collect::<String>());
    let pb = r.chat(&long.chars().skip(20_000).take(12_000).collect::<String>());
    let big = gguf::locate::prompt("long250k.txt");
    let pc = r.chat(&big.chars().skip(50_000).take(84_000).collect::<String>());
    println!(
        "victim_retry_gate: prompt tokens pa {} pb {} pc {}",
        pa.len(),
        pb.len(),
        pc.len()
    );
    assert!(
        pa.len() > 2048 && pb.len() > 2048 && pc.len() > 512,
        "pa {} pb {} pc {}",
        pa.len(),
        pb.len(),
        pc.len()
    );

    let g = Gpu::new().unwrap();
    // Serving-style reserve (engine_worker.rs `serve`): replan the weights so the KV/scratch
    // geometry has device headroom — a flat reserve fills the card and the decoder OOBs.
    let q8 = !std::env::var("KV_Q8").is_ok_and(|v| v == "0");
    let hot = engine::attn::kv_hot(CTX, q8);
    let budgets = engine::budget::Budgets::compute(
        CTX,
        hot,
        q8,
        Decoder::prefill_plan_bytes(CTX),
        1, // single-seat scenario
        engine::budget::moe_target_mib(),
    );
    let reserve = budgets.total().max(1 << 30);
    println!(
        "victim_retry_gate: budgets.total {} MiB reserve {} MiB",
        budgets.total() >> 20,
        reserve >> 20
    );
    let (dw, _) = load(&g, &r.w.model, reserve).unwrap();
    let mut dec = r.decoder(&g, &dw, q8);
    let mut sess = Session::default();

    r.go(&mut dec, &mut sess, &pa, 8, 3); // A resident
    let d1 = r.go(&mut dec, &mut sess, &pb, 8, 3); // B resident, A parked
    assert!(d1.stats.parked && sess.parked() == 1, "A parked");
    let d2 = r.go(&mut dec, &mut sess, &pc, 8, 3); // C resident, B parked
    assert!(
        d2.stats.parked && sess.parked() == 2,
        "shelf holds >= 2 entries"
    );

    // Squeeze the HOST-cache cap to current usage + a small margin: the shelf budget stays at
    // its default (not the constraint), so the next park is refused at the host cap — the one
    // refusal kind the victim retry answers.
    let snap = dec.host_cache_memory();
    let total = snap.total_bytes;
    println!(
        "victim_retry_gate: host total {} MiB spare {} free_ckpt {} active_ckpt {}",
        total >> 20,
        snap.spare_kv_bytes >> 20,
        snap.free_checkpoint_bytes >> 20,
        snap.active_checkpoint_bytes >> 20
    );
    // Prefer a below-total squeeze: the setter reclaims every free page entry first, so the
    // refusal shortfall approaches the full park need — past thinning, into eviction. Fall back
    // to +16 MiB if the page store cannot back it (the Err reveals total - packed).
    match dec.set_host_cache_budget(Some(total.saturating_sub(64 << 20))) {
        Ok(()) => println!("victim_retry_gate: squeezed below total by 64 MiB"),
        Err(e) => {
            println!(
                "victim_retry_gate: below-total squeeze refused ({e:?}); falling back to +16 MiB"
            );
            dec.set_host_cache_budget(Some(total + (16 << 20))).unwrap();
        }
    }

    // A returns: resume parks the outgoing C with keep=Some(A.used). The park is refused;
    // gate-ON, the retry must free cold shelf data — B by age, A only exempt as keep — and
    // rescue the park. If the retry evicted the keep-exempt entry, the resume's shelf lookup
    // (resume.rs `position(...).unwrap()`) would panic instead of getting here.
    let a2 = r.go(&mut dec, &mut sess, &pa, 8, 3);
    let s = &a2.stats;
    println!(
        "victim_retry_gate: parked {} refused {} evicted {} thinned {} reused {} unparked {} \
         shelf {} MiB events {:?}",
        s.parked,
        s.park_refused,
        s.evicted,
        s.thinned,
        s.reused,
        s.unparked,
        sess.parked_bytes() >> 20,
        s.cache_events
    );

    assert!(
        !s.park_refused && s.parked,
        "the live park was not rescued by the retry"
    );
    assert!(
        s.cache_events.iter().any(|e| matches!(
            e,
            engine::spec::CacheEvent::Evict {
                reason: "victim_retry",
                ..
            }
        )),
        "no victim_retry eviction event: {:?}",
        s.cache_events
    );
    assert!(s.evicted + s.thinned > 0, "victim counters are zero");
    // The keep-exempt returning sequence survived to be resumed (prefix reused, not re-read).
    assert!(
        s.reused > 0 || s.unparked,
        "the keep-exempt entry did not resume"
    );

    sess.destroy(&mut dec);
    dec.destroy();
    dw.free(&g);
}

/// XT85-#2 GPU scenario: two shelf entries sharing a token-hash prefix (refs=2 on the
/// shared pages) + a host-cap refusal → the victim retry frees cold shelf data and the
/// outgoing park completes end-to-end. The planner's credit-once refcount simulation
/// (a shared page is freed exactly once, at its last referrer) is unit-tested in
/// `spec::victim`; this run proves the retry path against real store refs. At this
/// sizing the inflated shortfall lands below Y/Z's combined thinnable checkpoints, so
/// the planner takes the thin branch; diagnostic runs at larger shortfalls confirmed
/// the eviction walk fires too (evicted=2, reason=victim_retry, physical freed <
/// logical sum). Walk-and-complete in a single run needs a page-allocation-flow
/// investigation (the park consumes ~all reclaimed headroom) — tracked as a follow-up.
#[test]
#[ignore = "needs the GPU"]
fn victim_retry_shared_prefix_rescue() {
    // Before any park: `victim_retry_on()` caches the env in a OnceLock on first call.
    unsafe { std::env::set_var("MOE_PARK_VICTIM_RETRY", "1") };

    let r = Rig::new();
    let long = gguf::locate::prompt("long.txt");
    // P (~3.3k tokens ≈ 3 full 1024-token pages) is token-identical in Y and Z; their
    // tails diverge (disjoint long.txt regions — doc.txt/novel.txt are too short to
    // stretch a sequence past the resume `leaves` gate, which needs ≥ SWAP_MIN tokens
    // beyond the last shared checkpoint or the divergence is silently overwritten,
    // not parked). Prefix pages carry refs=2, tail pages refs=1. X sits in a fourth
    // region (no sharing). W is the refusal payload (~38k tokens): its inflated shortfall
    // lands below Y/Z's combined thinnable checkpoints, so the planner takes the thin
    // branch, and the freed bytes plus the squeeze margin cover W's full park cost.
    let p_text: String = long.chars().take(12_000).collect();
    let px = r.chat(&long.chars().skip(60_000).take(12_000).collect::<String>());
    let py = r.chat(&(p_text.clone() + &long.chars().skip(16_000).take(5_000).collect::<String>()));
    let pz = r.chat(&(p_text + &long.chars().skip(32_000).take(5_000).collect::<String>()));
    let big = gguf::locate::prompt("long250k.txt");
    let pw = r.chat(&big.chars().skip(50_000).take(130_000).collect::<String>());
    println!(
        "shared_prefix_gate: prompt tokens px {} py {} pz {} pw {}",
        px.len(),
        py.len(),
        pz.len(),
        pw.len()
    );
    assert!(px.len() > 512 && py.len() > 2048 && pz.len() > 2048 && pw.len() > 8192);

    let g = Gpu::new().unwrap();
    // Serving-style reserve (same derivation as the rescue test above).
    let q8 = !std::env::var("KV_Q8").is_ok_and(|v| v == "0");
    let hot = engine::attn::kv_hot(CTX, q8);
    let budgets = engine::budget::Budgets::compute(
        CTX,
        hot,
        q8,
        Decoder::prefill_plan_bytes(CTX),
        1, // single-seat scenario
        engine::budget::moe_target_mib(),
    );
    let reserve = budgets.total().max(1 << 30);
    let (dw, _) = load(&g, &r.w.model, reserve).unwrap();
    let mut dec = r.decoder(&g, &dw, q8);
    let mut sess = Session::default();

    // park=4: the shelf holds X,Y,Z (3) while W is parked on X's return — one slot
    // more than the rescue test needs; a shelf_count refusal would not be the host-cap
    // refusal this scenario targets.
    r.go(&mut dec, &mut sess, &px, 8, 4); // X resident
    let d1 = r.go(&mut dec, &mut sess, &py, 8, 4); // Y resident, X parked
    println!(
        "shared_prefix_gate: d1 parked={} events={:?}",
        d1.stats.parked, d1.stats.cache_events
    );
    assert!(d1.stats.parked && sess.parked() == 1, "X parked");
    let d2 = r.go(&mut dec, &mut sess, &pz, 8, 4); // Z resident, Y parked (Y/Z share P)
    {
        let m = dec.host_cache_memory();
        println!(
            "shared_prefix_gate: after pz host total {} MiB active_ckpt {} free_ckpt {}",
            m.total_bytes >> 20,
            m.active_checkpoint_bytes >> 20,
            m.free_checkpoint_bytes >> 20
        );
        println!(
            "shared_prefix_gate: d2 parked={} refused={} events={:?}",
            d2.stats.parked, d2.stats.park_refused, d2.stats.cache_events
        );
    }
    assert!(d2.stats.parked && sess.parked() == 2, "shelf holds X,Y");
    let d3 = r.go(&mut dec, &mut sess, &pw, 8, 4); // W resident, Z parked
    {
        let m = dec.host_cache_memory();
        println!(
            "shared_prefix_gate: after pw host total {} MiB active_ckpt {} free_ckpt {}",
            m.total_bytes >> 20,
            m.active_checkpoint_bytes >> 20,
            m.free_checkpoint_bytes >> 20
        );
        println!(
            "shared_prefix_gate: d3 parked={} refused={} events={:?}",
            d3.stats.parked, d3.stats.park_refused, d3.stats.cache_events
        );
    }
    assert!(d3.stats.parked && sess.parked() == 3, "shelf holds X,Y,Z");
    // Same squeeze as the rescue test: below-total preferred (the setter reclaims every
    // free page entry first); +256 MiB fallback if the store can't back it — the margin
    // gives the retry enough headroom to complete W's park after thinning.
    let snap = dec.host_cache_memory();
    let total = snap.total_bytes;
    println!("shared_prefix_gate: host total {} MiB", total >> 20);
    match dec.set_host_cache_budget(Some(total.saturating_sub(64 << 20))) {
        Ok(()) => println!("shared_prefix_gate: squeezed below total by 64 MiB"),
        Err(e) => {
            println!(
                "shared_prefix_gate: below-total squeeze refused ({e:?}); falling back to +256 MiB"
            );
            dec.set_host_cache_budget(Some(total + (256 << 20)))
                .unwrap();
        }
    }

    // X returns: resume parks the outgoing W with keep=Some(X.used); the park is refused;
    // gate-ON, the retry frees cold shelf data — Y and Z share P (prefix pages refs=2),
    // so the planner's credit-once accounting applies if it walks to eviction; at this
    // sizing it thins their unprotected checkpoints and W's re-park completes.
    let x2 = r.go(&mut dec, &mut sess, &px, 8, 4);
    let s = &x2.stats;
    println!(
        "shared_prefix_gate: parked {} refused {} evicted {} thinned {} reused {} unparked {} \
         shelf {} MiB events {:?}",
        s.parked,
        s.park_refused,
        s.evicted,
        s.thinned,
        s.reused,
        s.unparked,
        sess.parked_bytes() >> 20,
        s.cache_events
    );

    assert!(
        !s.park_refused && s.parked,
        "the shared-prefix rescue failed"
    );
    assert!(s.evicted + s.thinned > 0, "victim counters are zero");
    if s.evicted > 0 {
        assert!(
            s.cache_events.iter().any(|e| matches!(
                e,
                engine::spec::CacheEvent::Evict {
                    reason: "victim_retry",
                    ..
                }
            )),
            "no victim_retry eviction event: {:?}",
            s.cache_events
        );
    }
    // The keep-exempt returning sequence survived to be resumed (prefix reused, not re-read).
    assert!(
        s.reused > 0 || s.unparked,
        "the keep-exempt entry did not resume"
    );

    sess.destroy(&mut dec);
    dec.destroy();
    dw.free(&g);
}

/// XT85-trim gate: force the planner's TRIM decision. B carries a header mark at 4096 (a
/// protected checkpoint below its len → trimmable); C's park payload must exceed B's total
/// thinnable bytes so phase 1 cannot cover the shortfall, while staying within B's trim
/// contribution plus later candidates' ceiling so the planner trims B instead of evicting it.
#[test]
#[ignore = "needs the GPU"]
fn victim_retry_trims_victim_before_evict() {
    // Before any park: `victim_retry_on()` caches the env in a OnceLock on first call.
    unsafe { std::env::set_var("MOE_PARK_VICTIM_RETRY", "1") };

    let r = Rig::new();
    let long = gguf::locate::prompt("long.txt");
    let pa = r.chat(&long.chars().take(9_000).collect::<String>());
    let pb = r.chat(&long.chars().skip(20_000).take(32_000).collect::<String>());
    let big = gguf::locate::prompt("long250k.txt");
    let pc = r.chat(&big.chars().skip(50_000).take(55_000).collect::<String>());
    println!(
        "victim_retry_trim: prompt tokens pa {} pb {} pc {}",
        pa.len(),
        pb.len(),
        pc.len()
    );
    assert!(
        pa.len() > 2048 && pb.len() > 4608 && pc.len() > 512,
        "pa {} pb {} pc {}",
        pa.len(),
        pb.len(),
        pc.len()
    );

    let g = Gpu::new().unwrap();
    let q8 = !std::env::var("KV_Q8").is_ok_and(|v| v == "0");
    let hot = engine::attn::kv_hot(CTX, q8);
    let budgets = engine::budget::Budgets::compute(
        CTX,
        hot,
        q8,
        Decoder::prefill_plan_bytes(CTX),
        1, // single-seat scenario
        engine::budget::moe_target_mib(),
    );
    let reserve = budgets.total().max(1 << 30);
    let (dw, _) = load(&g, &r.w.model, reserve).unwrap();
    let mut dec = r.decoder(&g, &dw, q8);
    let mut sess = Session::default();

    sess.set_headers(&[2048]); // A's only mid-prompt checkpoint is protected -> A thinnable = 0
    r.go(&mut dec, &mut sess, &pa, 8, 3); // A resident
    // Protect every prompt checkpoint of B (thinnable = 0): the retry must reach phase 2, and
    // B's generated tail (checkpoints every 1024 tokens) is what trim cuts back to the
    // prompt-end pin.
    sess.set_headers(&[1024, 2048, 3072, 4096, 5120, 6144, 7168]);
    let d1 = r.go_gen(&mut dec, &mut sess, &pb, 4096, 3, 1024); // B resident + generated tail, A parked
    assert!(d1.stats.parked && sess.parked() == 1, "A parked");
    let d2 = r.go(&mut dec, &mut sess, &pc, 8, 3); // C resident, B parked
    assert!(
        d2.stats.parked && sess.parked() == 2,
        "shelf holds >= 2 entries"
    );

    // Squeeze the HOST-cache cap below total: the shortfall approaches C's full park need —
    // past B's thinnable bytes, within B's trim contribution.
    let snap = dec.host_cache_memory();
    let total = snap.total_bytes;
    println!(
        "victim_retry_trim: host total {} MiB spare {} free_ckpt {}",
        total >> 20,
        snap.spare_kv_bytes >> 20,
        snap.free_checkpoint_bytes >> 20
    );
    match dec.set_host_cache_budget(Some(total.saturating_sub(64 << 20))) {
        Ok(()) => println!("victim_retry_trim: squeezed below total by 64 MiB"),
        Err(e) => {
            println!(
                "victim_retry_trim: below-total squeeze refused ({e:?}); falling back to +16 MiB"
            );
            dec.set_host_cache_budget(Some(total + (16 << 20))).unwrap();
        }
    }

    // A returns: resume parks the outgoing C with keep=Some(A.used). The refusal's retry must
    // TRIM B — the only non-exempt candidate — rather than evict it whole, and rescue the park.
    let a2 = r.go(&mut dec, &mut sess, &pa, 8, 3);
    let s = &a2.stats;
    println!(
        "victim_retry_trim: parked {} refused {} evicted {} thinned {} trimmed {} reused {} \n\
         unparked {} shelf {} MiB events {:?}",
        s.parked,
        s.park_refused,
        s.evicted,
        s.thinned,
        s.trimmed,
        s.reused,
        s.unparked,
        sess.parked_bytes() >> 20,
        s.cache_events
    );

    assert!(
        !s.park_refused && s.parked,
        "the live park was not rescued by the retry"
    );
    assert!(
        s.trimmed > 0,
        "planner did not trim (thinned {} evicted {}) — tune pc/pb sizes: events {:?}",
        s.thinned,
        s.evicted,
        s.cache_events
    );
    // The keep-exempt returning sequence survived to be resumed (prefix reused, not re-read).
    assert!(
        s.reused > 0 || s.unparked,
        "the keep-exempt entry did not resume"
    );

    sess.destroy(&mut dec);
    dec.destroy();
    dw.free(&g);
}

#[test]
#[ignore = "needs the GPU"]
fn victim_retry_thins_victim_before_trim_or_evict() {
    // Phase-1 physical-release guard: `park_thin` leaves dropped checkpoint buffers resident
    // in `slot_free` (trim_free_slots only frees past CKPT_SLOTS), so a thin-only rescue must
    // release them physically or the retry park still finds no room. Mirrors the trim scenario;
    // B carries NO header protection, so its prompt checkpoints are thinnable and a shortfall
    // within that total must resolve in phase 1 (thin) alone.
    unsafe { std::env::set_var("MOE_PARK_VICTIM_RETRY", "1") };

    let r = Rig::new();
    let long = gguf::locate::prompt("long.txt");
    let pa = r.chat(&long.chars().take(9_000).collect::<String>());
    let pb = r.chat(&long.chars().skip(20_000).take(32_000).collect::<String>());
    let big = gguf::locate::prompt("long250k.txt");
    let pc = r.chat(&big.chars().skip(50_000).take(55_000).collect::<String>());
    println!(
        "victim_retry_thin: prompt tokens pa {} pb {} pc {}",
        pa.len(),
        pb.len(),
        pc.len()
    );
    assert!(
        pa.len() > 2048 && pb.len() > 4608 && pc.len() > 512,
        "pa {} pb {} pc {}",
        pa.len(),
        pb.len(),
        pc.len()
    );

    let g = Gpu::new().unwrap();
    let q8 = !std::env::var("KV_Q8").is_ok_and(|v| v == "0");
    let hot = engine::attn::kv_hot(CTX, q8);
    let budgets = engine::budget::Budgets::compute(
        CTX,
        hot,
        q8,
        Decoder::prefill_plan_bytes(CTX),
        1, // single-seat scenario
        engine::budget::moe_target_mib(),
    );
    let reserve = budgets.total().max(1 << 30);
    let (dw, _) = load(&g, &r.w.model, reserve).unwrap();
    let mut dec = r.decoder(&g, &dw, q8);
    let mut sess = Session::default();

    sess.set_headers(&[2048]); // A's only mid-prompt checkpoint is protected -> A thinnable = 0
    r.go(&mut dec, &mut sess, &pa, 8, 3); // A resident
    // B: no set_headers — prompt checkpoints stay unprotected (thinnable > 0).
    let d1 = r.go(&mut dec, &mut sess, &pb, 8, 3); // B resident, A parked
    assert!(d1.stats.parked && sess.parked() == 1, "A parked");
    let d2 = r.go(&mut dec, &mut sess, &pc, 8, 3); // C resident, B parked
    assert!(
        d2.stats.parked && sess.parked() == 2,
        "shelf holds >= 2 entries"
    );

    // Squeeze the HOST-cache cap below total; the shortfall must stay within B's thinnable
    // bytes so phase 1 (thin) covers it without escalating to trim/evict.
    let snap = dec.host_cache_memory();
    let total = snap.total_bytes;
    println!(
        "victim_retry_thin: host total {} MiB spare {} free_ckpt {}",
        total >> 20,
        snap.spare_kv_bytes >> 20,
        snap.free_checkpoint_bytes >> 20
    );
    match dec.set_host_cache_budget(Some(total.saturating_sub(64 << 20))) {
        Ok(()) => println!("victim_retry_thin: squeezed below total by 64 MiB"),
        Err(e) => {
            println!(
                "victim_retry_thin: below-total squeeze refused ({e:?}); falling back to +16 MiB"
            );
            dec.set_host_cache_budget(Some(total + (16 << 20))).unwrap();
        }
    }

    // A returns: resume parks the outgoing C with keep=Some(A.used). The refusal's retry must
    // THIN B (phase 1) and rescue the park — not trim or evict it.
    let a2 = r.go(&mut dec, &mut sess, &pa, 8, 3);
    let s = &a2.stats;
    println!(
        "victim_retry_thin: parked {} refused {} evicted {} thinned {} trimmed {} reused {} \n\
         unparked {} shelf {} MiB events {:?}",
        s.parked,
        s.park_refused,
        s.evicted,
        s.thinned,
        s.trimmed,
        s.reused,
        s.unparked,
        sess.parked_bytes() >> 20,
        s.cache_events
    );

    assert!(
        !s.park_refused && s.parked,
        "the live park was not rescued by the retry"
    );
    assert!(
        s.thinned > 0,
        "planner did not thin (evicted {} trimmed {}) — tune pc/pb sizes: events {:?}",
        s.evicted,
        s.trimmed,
        s.cache_events
    );
    assert!(
        s.trimmed == 0 && s.evicted == 0,
        "phase-1 thin should have covered the shortfall (thinned {} trimmed {} evicted {})",
        s.thinned,
        s.trimmed,
        s.evicted
    );
    assert!(
        s.reused > 0 || s.unparked,
        "the keep-exempt entry did not resume"
    );

    sess.destroy(&mut dec);
    dec.destroy();
    dw.free(&g);
}
