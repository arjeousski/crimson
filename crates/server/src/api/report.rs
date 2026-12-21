//! What a reply reports besides the text (timings, usage, tool calls) and the metrics endpoint.

use super::*;

mod cache;
use cache::{cache_event, cache_memory};

pub(super) fn prompt_progress(p: crate::worker::PromptProgress) -> Value {
    json!({
        "total": p.total,
        "cache": p.cache,
        "processed": p.processed,
        "time_ms": p.elapsed.as_millis(),
    })
}

pub(super) fn timings(s: &GenStats) -> Value {
    let per = |n: usize, secs: f64| {
        let (ms, n) = (secs * 1e3, n as f64);
        (
            ms,
            if n > 0.0 { ms / n } else { 0.0 },
            if secs > 0.0 { n / secs } else { 0.0 },
        )
    };
    let (pm, ppt, pps) = per(s.prompt_n, s.prompt_s);
    let (gm, gpt, gps) = per(s.predicted_n, s.predicted_s);
    let mut fields = json!({
        "cache_n": s.cache_n,
        "prefix_n": s.prefix_n,
        "prompt_n": s.prompt_n,
        "prompt_ms": pm,
        "prompt_per_token_ms": ppt,
        "prompt_per_second": pps,
        "predicted_n": s.predicted_n,
        "predicted_ms": gm,
        "predicted_per_token_ms": gpt,
        "predicted_per_second": gps,
        "draft_n": s.draft_n,
        "draft_n_accepted": s.draft_n_accepted,
        "draft_n_short_miss": s.short_miss,
        "image_n": s.image_n,
        "image_encoded_n": s.image_encoded,
        "image_ms": s.image_s * 1e3,
        "parked": s.parked,
        "unparked": s.unparked,
        "swap_ms": s.swap_s * 1e3,
        "park_refused": s.session.park_refused,
        "evicted_n": s.session.evicted_n,
        "thinned_n": s.session.thinned_n,
        "resume": (!s.session.resume.is_empty()).then_some(s.session.resume),
        "ckpt_n": s.session.ckpt_n,
        "ckpt_ms": s.session.ckpt_s * 1e3,
        "flip_n": s.session.flip_n,
        "flip_ms": s.session.flip_s * 1e3,
        "tier_ms": s.session.tier_s * 1e3,
        "pre_ms": {
            "resume": s.session.pre_resume_s * 1e3,
            "shortlist": s.session.pre_short_s * 1e3,
            "suffix_join": s.session.pre_join_s * 1e3,
        },
        "slot_promotions": s.session.slot_promotions.map(|[t, m]| json!({"trunk": t, "mtp": m})),
        "seq": s.session.seq,
        "switched": s.session.switched,
        "switch_ms": s.session.switch_s * 1e3,
        "load_ms": s.load_s * 1e3,
        "queue_ms": s.queue_s * 1e3,
        "ttft_ms": s.first_s * 1e3,
        "total_ms": s.total_s * 1e3,
        "rounds": s.round_ms.len(),
        "round_ms": spread(&s.round_ms),
        "host_us": (!s.host_us.is_empty()).then(|| {
            s.host_us
                .iter()
                .map(|&(k, us)| (k.to_string(), json!((10.0 * us).round() / 10.0)))
                .collect::<serde_json::Map<_, _>>()
        }),
    });
    if s.bridge_rounds > 0 || s.mtp_short > 0 || s.mtp_probes > 0 {
        fields["speculation"] = json!({
        "mtp_short": s.mtp_short,
        "mtp_probes": s.mtp_probes,
        "bridge_rounds": s.bridge_rounds,
        "bridge_drafted": s.bridge_drafted,
        "bridge_accepted": s.bridge_accepted,
        });
    }
    if let Some(stats) = &s.session.h20 {
        fields["h20"] = stats.clone();
    }
    fields["sibling_rounds"] = json!(s.session.sibling_rounds);
    fields["pair_rounds"] = json!(s.session.pair_rounds);
    fields["prefill_wait_ms"] = json!(s.session.prefill_wait_s * 1e3);
    if let Some(d) = &s.session.swarm {
        fields["swarm"] = swarm::report(d);
    }
    if let Some(report) = &s.session.checkpoint {
        fields["native_checkpoint"] = report.clone();
    }
    fields["cache_memory"] = s.session.cache_memory.map_or(Value::Null, cache_memory);
    fields["cache_events"] = Value::Array(s.session.cache_events.iter().map(cache_event).collect());
    fields
}

/// min / p10 / median / p90 / max, linear between the closest ranks (numpy's default; the same
/// definition as `benchrun::spread`). `null` without values.
pub(super) fn spread(v: &[f32]) -> Value {
    if v.is_empty() {
        return Value::Null;
    }
    let mut v: Vec<f64> = v.iter().map(|&x| x as f64).collect();
    v.sort_by(f64::total_cmp);
    let q = |q: f64| {
        let h = (v.len() - 1) as f64 * q;
        let (lo, f) = (h.floor() as usize, h.fract());
        v[lo] + f * (v[(lo + 1).min(v.len() - 1)] - v[lo])
    };
    json!({"min": v[0], "p10": q(0.1), "median": q(0.5), "p90": q(0.9), "max": v[v.len() - 1]})
}

pub(super) fn usage(s: &GenStats, image_tokens: usize) -> Value {
    let prompt = s.prompt_n + s.cache_n;
    let mut details = json!({"cached_tokens": s.cache_n});
    if image_tokens > 0 {
        details["image_tokens"] = json!(image_tokens);
    }
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": s.predicted_n,
        "total_tokens": prompt + s.predicted_n,
        "prompt_tokens_details": details,
        "completion_tokens_details": json!({"reasoning_tokens": s.reasoning_n}),
    })
}

pub(super) fn finish_reason(stats: &GenStats, stopped: bool, calls: bool) -> &'static str {
    match (stats.eog || stopped, calls) {
        (true, true) => "tool_calls",
        (true, false) => "stop",
        (false, _) => "length",
    }
}

fn call_id(id: &str, n: usize) -> String {
    format!("call_{}_{n}", id.trim_start_matches("chatcmpl-"))
}

/// OpenAI's shape of the tool calls of a whole answer.
pub(super) fn tool_calls_json(id: &str, calls: &[ToolCall]) -> Value {
    Value::Array(
        calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                json!({
                    "id": call_id(id, i),
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                })
            })
            .collect(),
    )
}

/// The streaming fragments of one delta. A call starts with its index, id and name; what follows
/// carries the index and more of the arguments' text. `n` = calls started so far.
pub(super) fn call_parts_json(id: &str, n: &mut usize, parts: Vec<CallPart>) -> Value {
    let mut frags: Vec<Value> = Vec::new();
    for p in parts {
        match p {
            CallPart::Start(name) => {
                frags.push(json!({
                    "index": *n,
                    "id": call_id(id, *n),
                    "type": "function",
                    "function": {"name": name, "arguments": ""},
                }));
                *n += 1;
            }
            CallPart::Args(a) => match frags.last_mut() {
                Some(f) => {
                    let s = f["function"]["arguments"]
                        .as_str()
                        .unwrap_or("")
                        .to_string()
                        + &a;
                    f["function"]["arguments"] = Value::String(s);
                }
                None => frags.push(json!({
                    "index": n.saturating_sub(1),
                    "function": {"arguments": a},
                })),
            },
        }
    }
    Value::Array(frags)
}

impl Metrics {
    /// An abandoned job is an engine failure. A client dropping a queued
    /// request or cutting a stream short is counted separately.
    pub(super) fn complete(&self, stats: Option<&GenStats>, disconnected: bool) {
        if let Some(stats) = stats {
            if disconnected {
                self.disconnected.fetch_add(1, Ordering::Relaxed);
            }
            self.prompt_tokens
                .fetch_add(stats.prompt_n as u64, Ordering::Relaxed);
            self.cached_tokens
                .fetch_add(stats.cache_n as u64, Ordering::Relaxed);
            self.predicted_tokens
                .fetch_add(stats.predicted_n as u64, Ordering::Relaxed);
            self.prompt_us
                .fetch_add((stats.prompt_s * 1e6) as u64, Ordering::Relaxed);
            self.predicted_us
                .fetch_add((stats.predicted_s * 1e6) as u64, Ordering::Relaxed);
            self.drafted
                .fetch_add(stats.draft_n as u64, Ordering::Relaxed);
            self.accepted
                .fetch_add(stats.draft_n_accepted as u64, Ordering::Relaxed);
        } else {
            self.failures.fetch_add(1, Ordering::Relaxed);
        }
        self.pending.fetch_sub(1, Ordering::Relaxed);
    }
}

pub(super) async fn metrics(State(app): State<Arc<App>>) -> String {
    let m = &app.metrics;
    let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let rows = [
        (
            "requests_total",
            "counter",
            "Chat requests accepted.",
            g(&m.requests) as f64,
        ),
        (
            "request_failures_total",
            "counter",
            "Requests that ended in an engine error.",
            g(&m.failures) as f64,
        ),
        (
            "requests_disconnected_total",
            "counter",
            "Clients gone at job completion, excluding engine failures.",
            g(&m.disconnected) as f64,
        ),
        (
            "requests_pending",
            "gauge",
            "Requests queued or running.",
            g(&m.pending) as f64,
        ),
        (
            "prompt_tokens_total",
            "counter",
            "Prompt tokens decoded.",
            g(&m.prompt_tokens) as f64,
        ),
        (
            "prompt_tokens_cached_total",
            "counter",
            "Prompt tokens taken from kept state.",
            g(&m.cached_tokens) as f64,
        ),
        (
            "prompt_seconds_total",
            "counter",
            "Prompt processing time.",
            g(&m.prompt_us) as f64 * 1e-6,
        ),
        (
            "tokens_predicted_total",
            "counter",
            "Generated tokens.",
            g(&m.predicted_tokens) as f64,
        ),
        (
            "tokens_predicted_seconds_total",
            "counter",
            "Generation time.",
            g(&m.predicted_us) as f64 * 1e-6,
        ),
        (
            "draft_tokens_total",
            "counter",
            "MTP drafts offered to the trunk.",
            g(&m.drafted) as f64,
        ),
        (
            "draft_tokens_accepted_total",
            "counter",
            "MTP drafts the trunk confirmed.",
            g(&m.accepted) as f64,
        ),
        (
            "model_loaded",
            "gauge",
            "1 while the model sits in VRAM.",
            app.loaded.load(Ordering::Relaxed) as u8 as f64,
        ),
    ];
    let mut s = String::new();
    for (name, ty, help, v) in rows {
        s += &format!(
            "# HELP amd_engine_{name} {help}\n# TYPE amd_engine_{name} {ty}\namd_engine_{name} {v}\n"
        );
    }
    s
}

/// Report the actual resident prefill layout without loading a lazy decoder.
pub(super) fn prefill_layout(app: &App, config: &mut Value) {
    let active = app
        .loaded
        .load(Ordering::Acquire)
        .then(|| app.chunk.load(Ordering::Relaxed))
        .filter(|n| *n > 0);
    if config.get("prefill_chunk_tokens").is_some()
        && let Some(n) = active.or_else(engine::decode::Decoder::prefill_chunk)
    {
        config["prefill_chunk_tokens"] = json!(n);
        let batch = match active {
            Some(_) => app.batch.load(Ordering::Relaxed).max(n),
            None => n,
        };
        config["prefill_batch_tokens"] = active.map_or(Value::Null, |_| json!(batch));
        let ctx = app.ctx as u32;
        let hardware = config["resources"]["hardware"].as_str();
        let hot = config["kv_hot"]
            .as_u64()
            .map(|v| v as u32)
            .unwrap_or_else(|| engine::attn::kv_hot(ctx, true));
        let plan = engine::decode::Decoder::prefill_batch_plan_on(hardware, ctx, hot, n, batch);
        let fast = hardware.map(|name| engine::decode::Decoder::xtx_prefill_for(name, n, batch));
        config["xtx_prefill"] = json!(fast);
        config["prefill_scratch_bytes"] = json!(plan.bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::spec::{CacheEvent, CacheMemory, ParkAttempt, ParkOutcome};

    #[test]
    fn report_parking_reasons_victims_and_consumed_branches() {
        let mut g = GenStats::default();
        g.session.cache_events = vec![
            CacheEvent::Park(ParkAttempt {
                outcome: ParkOutcome::Refused,
                reason: "host_cache_budget",
                tokens: 9000,
                handed: true,
                requested_bytes: 4096,
                before_bytes: 3072,
                budget_bytes: 8192,
                ..Default::default()
            }),
            CacheEvent::Restore {
                tokens: 5000,
                handed: true,
                reused: 2048,
                retained: false,
                branch: true,
            },
            CacheEvent::Evict {
                tokens: 3100,
                handed: false,
                reason: "shelf_count",
            },
        ];
        g.session.cache_memory = Some(CacheMemory {
            parked_payload_bytes: 3000,
            parked_token_bytes: 72,
            buffers: engine::decode::HostCacheMemory {
                budget_bytes: Some(4096),
                total_bytes: 3000,
                peak_bytes: 4000,
                ..Default::default()
            },
            ..Default::default()
        });
        let t = timings(&g);
        let events = &t["cache_events"];
        assert_eq!(events[0]["reason"], "host_cache_budget");
        assert_eq!(events[0]["result"], "refused");
        assert_eq!(events[0]["changed_existing"], false);
        assert_eq!(events[1]["kind"], "restore");
        assert_eq!(events[1]["branch"], true);
        assert_eq!(events[1]["retained"], false);
        assert_eq!(events[2]["tokens"], 3100);
        let m = &t["cache_memory"];
        assert_eq!(m["shelf_bytes"], 3072);
        assert_eq!(m["total_bytes"], 3000);
        assert_eq!(m["budget_bytes"], 4096);
    }
}
