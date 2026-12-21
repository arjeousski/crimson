//! The HTTP layer against a scripted worker (no GPU): request mapping, both answer shapes, stop
//! strings, limits, errors and cancellation. Transport tests use a byte vocabulary.
//! Qwen template and vision tests also use the local model files when present.
#[path = "http/fixture.rs"]
mod fixture;
#[path = "http/progress.rs"]
mod progress;
use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use server::api::{App, router};
use server::worker::{Command, Failure, GenStats, Job, Sampling};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tower::ServiceExt;

fn weights() -> Option<&'static model::Weights> {
    static W: OnceLock<Option<model::Weights>> = OnceLock::new();
    W.get_or_init(|| {
        let p = model::gguf::locate::model_path();
        p.exists().then(|| model::Weights::open(&p).unwrap())
    })
    .as_ref()
}

/// What the scripted worker does and what it saw.
#[derive(Default)]
struct Script {
    /// The answer as text; an end-of-generation token follows it.
    reply: String,
    /// Explicit IDs for replies mixing ordinary text and protocol tokens.
    reply_ids: Option<Vec<u32>>,
    /// Pause between groups of tokens.
    pace: Duration,
    /// Tokens per group, as a speculation round hands them over (1 … 4; 0 = 2).
    round: usize,
    fail: Option<Failure>,
    // seen:
    prompts: Vec<Vec<u32>>,
    max_tokens: Vec<usize>,
    sampling: Vec<Sampling>,
    cache_prompt: Vec<bool>,
    match_prefill: Vec<bool>,
    seeds: Vec<Option<u32>>,
    /// Per job: (first cell, grid, content id) of every image.
    images: Vec<Vec<(usize, vision::Grid, u64)>>,
    /// Tokens handed out per job, and whether the job was ended by the sink or the cancel flag.
    emitted: Vec<usize>,
    cut: Vec<bool>,
    /// Unload requests the worker took (the card is freed, the process stays up).
    unloads: usize,
}

struct Rig {
    app: Arc<App>,
    router: Router,
    script: Arc<Mutex<Script>>,
}

fn rig(ctx: usize, reply: &str) -> Option<Rig> {
    rig_wait(ctx, reply, Duration::from_secs(3))
}

/// `wait`: how long a streaming request waits for the engine before it answers.
fn rig_wait(ctx: usize, reply: &str, wait: Duration) -> Option<Rig> {
    rig_with(ctx, reply, wait, None)
}

/// A rig that takes images of `tokens` (min, max) embeddings; `None` if the mmproj file is absent.
fn rig_vision(ctx: usize, reply: &str, tokens: (u32, u32)) -> Option<Rig> {
    rig_vision_mode(ctx, reply, tokens, false)
}

fn rig_vision_mode(ctx: usize, reply: &str, tokens: (u32, u32), strict_max: bool) -> Option<Rig> {
    let p = model::gguf::locate::mmproj_path();
    let m = model::gguf::Model::open(p).ok()?;
    let v = server::api::VisionApi {
        cfg: vision::Config::from_gguf(&m).unwrap(),
        min_tokens: tokens.0,
        max_tokens: tokens.1,
        strict_max,
        cap: tokens.1.max(1088),
    };
    rig_with(ctx, reply, Duration::from_secs(3), Some(v))
}

fn rig_with(
    ctx: usize,
    reply: &str,
    wait: Duration,
    vision: Option<server::api::VisionApi>,
) -> Option<Rig> {
    Some(scripted(&weights()?.model, ctx, reply, wait, vision, false))
}

fn transport(reply: &str) -> Rig {
    scripted(
        fixture::model(),
        4096,
        reply,
        Duration::from_secs(3),
        None,
        false,
    )
}

fn scripted(
    m: &model::gguf::Model,
    ctx: usize,
    reply: &str,
    wait: Duration,
    vision: Option<server::api::VisionApi>,
    h20_side: bool,
) -> Rig {
    let (tx, rx) = std::sync::mpsc::channel::<Command>();
    let mut app = App::new(m, ctx, tx, Arc::new(AtomicBool::new(false))).unwrap();
    app.stream_wait = wait;
    app.vision = vision;
    if h20_side {
        app.config["h20_side"] = json!(true);
    }
    let app = Arc::new(app);
    let script = Arc::new(Mutex::new(Script {
        reply: reply.into(),
        ..Script::default()
    }));
    let (a, s) = (app.clone(), script.clone());
    std::thread::spawn(move || {
        while let Ok(cmd) = rx.recv() {
            let Job {
                req,
                mut sink,
                cancel,
                ..
            } = match cmd {
                Command::Gen(j) => j,
                #[cfg(feature = "probe4")]
                Command::Probe4(_) => panic!("HTTP must not dispatch private probes"),
                unload @ Command::Unload { .. } => {
                    s.lock().unwrap().unloads += 1;
                    unload.unloaded();
                    continue;
                }
            };
            let (mut toks, pace, fail, round) = {
                let mut s = s.lock().unwrap();
                s.prompts.push(req.prompt.clone());
                s.max_tokens.push(req.max_tokens);
                s.sampling.push(req.sampling);
                s.cache_prompt.push(req.cache_prompt);
                s.match_prefill.push(req.match_prefill);
                s.seeds.push(req.seed);
                s.images.push(
                    req.images
                        .iter()
                        .map(|i| (i.at, i.px.grid(), i.id))
                        .collect(),
                );
                let round = if s.round == 0 { 2 } else { s.round };
                (
                    s.reply_ids
                        .clone()
                        .unwrap_or_else(|| a.tok.encode(&s.reply, true)),
                    s.pace,
                    s.fail.clone(),
                    round,
                )
            };
            if let Some(f) = fail {
                sink.finish(Err(f));
                continue;
            }
            sink.prompt_progress(server::worker::PromptProgress {
                total: req.prompt.len(),
                processed: req.prompt.len(),
                elapsed: Duration::from_millis(500),
                cache: 0,
            });
            toks.push(a.eog[0]);
            let whole = toks.len();
            toks.truncate(req.max_tokens);
            let (mut n, mut cut) = (0, false);
            for g in toks.chunks(round) {
                if cancel.load(Ordering::Relaxed) {
                    cut = true;
                    break;
                }
                std::thread::sleep(pace);
                n += g.len();
                if !sink.tokens(g) {
                    cut = n < toks.len();
                    break;
                }
            }
            {
                let mut s = s.lock().unwrap();
                s.emitted.push(n);
                s.cut.push(cut);
            }
            sink.finish(Ok(GenStats {
                prompt_n: req.prompt.len(),
                cache_n: 0,
                prefix_n: 0,
                prompt_s: 0.5,
                predicted_n: n,
                predicted_s: 0.25,
                reasoning_n: 0,
                draft_n: 4,
                draft_n_accepted: 3,
                eog: n == whole,
                load_s: 0.0,
                queue_s: 0.0625,
                first_s: 0.5,
                total_s: 0.75,
                round_ms: vec![5.0, 7.0, 6.0, 9.0, 6.5],
                host_us: vec![("ple", 21.04), ("trunk_wait", 4012.5)],
                short_miss: 1,
                mtp_short: 0,
                mtp_probes: 0,
                bridge_rounds: 0,
                bridge_drafted: 0,
                bridge_accepted: 0,
                image_n: req.images.len(),
                image_encoded: req.images.len(),
                image_s: 0.125,
                parked: false,
                unparked: true,
                swap_s: 0.002,
                session: Default::default(),
            }));
        }
    });
    Rig {
        router: router(app.clone()),
        app,
        script,
    }
}

async fn call(r: &Rig, method: &str, path: &str, body: Option<Value>) -> (StatusCode, String) {
    let req = Request::builder().method(method).uri(path);
    let req = match body {
        Some(b) => req
            .header("content-type", "application/json")
            .body(Body::from(b.to_string())),
        None => req.body(Body::empty()),
    }
    .unwrap();
    let resp = r.router.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn chat(r: &Rig, body: Value) -> (StatusCode, Value) {
    let (s, b) = call(r, "POST", "/v1/chat/completions", Some(body)).await;
    (s, serde_json::from_str(&b).unwrap())
}

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

#[tokio::test]
async fn cached_chat_tokens_match_full_encoding() {
    let Some(r) = rig(65536, "<think>checked</think>done") else {
        return eprintln!("model absent, skipped");
    };
    let source = "let café = '文';\r\n".repeat(512);
    let request = json!({
        "reasoning_effort": "high", "max_tokens": 64,
        "messages": [
            {"role": "user", "content": format!("Read this source.\n{source}<|im_start|>\n<|im_sta")},
            {"role": "assistant", "reasoning_content": "I need the file.", "tool_calls": [
                {"id": "read1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "read1", "content": source},
        ],
        "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
    });
    let mut edited = request.clone();
    edited["messages"][0]["content"] = json!("The prompt was compacted.");
    edited["messages"]
        .as_array_mut()
        .unwrap()
        .push(json!({"role": "user", "content": "Summarize what you found."}));
    let mut bypass = request.clone();
    bypass["cache_prompt"] = json!(false);

    let expected = async |body: Value| {
        let (status, response) = call(&r, "POST", "/apply-template", Some(body)).await;
        assert_eq!(status, StatusCode::OK, "{response}");
        let rendered: Value = serde_json::from_str(&response).unwrap();
        let prompt = rendered["prompt"].as_str().unwrap();
        assert!(prompt.contains("Reasoning effort is set to high."));
        r.app.tok.encode(prompt, true)
    };
    let base_ids = expected(request.clone()).await;
    let edited_ids = expected(edited.clone()).await;
    for (body, ids) in [
        (&request, &base_ids),
        (&request, &base_ids),
        (&bypass, &base_ids),
        (&edited, &edited_ids),
    ] {
        assert_eq!(chat(&r, body.clone()).await.0, StatusCode::OK);
        assert_eq!(r.script.lock().unwrap().prompts.last(), Some(ids));
    }

    let (a, b) = tokio::join!(chat(&r, request), chat(&r, edited));
    assert_eq!(a.0, StatusCode::OK);
    assert_eq!(b.0, StatusCode::OK);
    let script = r.script.lock().unwrap();
    let concurrent = &script.prompts[4..];
    assert_eq!(concurrent.len(), 2);
    assert!(concurrent.contains(&base_ids));
    assert!(concurrent.contains(&edited_ids));
    assert_eq!(script.cache_prompt, [true, true, false, true, true, true]);
}

/// The `data:` payloads of an SSE body.
fn events(body: &str) -> Vec<String> {
    body.split("\n\n")
        .filter(|e| !e.is_empty())
        .map(|e| e.strip_prefix("data: ").expect(e).to_string())
        .collect()
}

const ANSWER: &str = "\nLet me think — größer.\n</think>\n\nHello, 世界! Done.";

#[tokio::test]
async fn greedy_tools_match_cold_prefill_with_or_without_caching() {
    let r = transport("ok");
    let mut body = json!({
        "messages": user("Check the calendar."),
        "tools": [{"type":"function", "function":{"name":"calendar","parameters":{"type":"object"}}}],
        "temperature": 0.0,
    });
    for (cache, temp, choice) in [
        (true, 0.0, "auto"),
        (false, 0.0, "auto"),
        (true, 0.7, "auto"),
        (true, 0.0, "none"),
    ] {
        body["cache_prompt"] = json!(cache);
        body["temperature"] = json!(temp);
        body["tool_choice"] = json!(choice);
        assert_eq!(chat(&r, body.clone()).await.0, StatusCode::OK);
    }
    assert_eq!(
        r.script.lock().unwrap().match_prefill,
        [true, true, false, false]
    );
}

#[tokio::test]
async fn private_side_requires_the_whole_explicit_output_reserve() {
    let r = scripted(
        fixture::model(),
        4096,
        "ok",
        Duration::from_secs(3),
        None,
        true,
    );
    let mut body = json!({
        "messages": user("Check the calendar."),
        "metadata": {"session_id":"one","branch_id":"main"},
        "max_tokens":4096,
    });
    // Ordinary requests retain the existing best-effort limit.
    let (status, reply) = chat(&r, body.clone()).await;
    assert_eq!(status, StatusCode::OK);
    let room = 4096 - reply["usage"]["prompt_tokens"].as_u64().unwrap();
    body.as_object_mut().unwrap().remove("max_tokens");
    body["h20_side"] = json!(2048);
    for key in ["max_tokens", "max_completion_tokens", "n_predict"] {
        let mut req = body.clone();
        req[key] = json!(room + 1);
        let (status, error) = chat(&r, req.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["error"]["type"], "exceed_context_size_error");
        req[key] = json!(room);
        assert_eq!(chat(&r, req).await.0, StatusCode::OK);
    }
    assert_eq!(r.script.lock().unwrap().prompts.len(), 4);
}

#[tokio::test]
async fn private_side_keeps_its_fork_when_main_uses_greedy_tools() {
    let r = scripted(
        fixture::model(),
        4096,
        "ok",
        Duration::from_secs(3),
        None,
        true,
    );
    let mut body = json!({
        "messages": user("Check the calendar."),
        "tools": [{"type":"function", "function":{"name":"calendar","parameters":{"type":"object"}}}],
        "metadata": {"session_id":"one","branch_id":"main"},
        "temperature": 0.0,
    });
    assert_eq!(chat(&r, body.clone()).await.0, StatusCode::OK);
    body["h20_side"] = json!(2048);
    assert_eq!(chat(&r, body).await.0, StatusCode::OK);
    assert_eq!(r.script.lock().unwrap().match_prefill, [true, false]);
}

#[tokio::test]
async fn cache_prompt_false_reaches_worker() {
    let Some(r) = rig(4096, ANSWER) else { return };
    let (status, _) = chat(&r, json!({"messages": user("hi"), "cache_prompt": false})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(r.script.lock().unwrap().cache_prompt, [false]);
}

#[tokio::test]
async fn non_streaming_answer() {
    let Some(r) = rig(4096, ANSWER) else {
        return eprintln!("model absent, skipped");
    };
    let (s, v) = chat(
        &r,
        json!({"model": "whatever", "messages": user("hi"), "seed": 7}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["model"], "amd-engine");
    let c = &v["choices"][0];
    assert_eq!(c["message"]["role"], "assistant");
    assert_eq!(c["message"]["reasoning_content"], "Let me think — größer.");
    assert_eq!(c["message"]["content"], "Hello, 世界! Done.");
    assert_eq!(c["finish_reason"], "stop");

    let sc = r.script.lock().unwrap();
    let np = sc.prompts[0].len();
    // what the engine got is the rendered prompt, thinking on, with the model card's defaults
    let want = r.app.tpl.render(&user("hi"), None, None, true).unwrap();
    assert!(want.ends_with("<think>"));
    assert_eq!(sc.prompts[0], r.app.tok.encode(&want, true));
    assert_eq!(sc.max_tokens[0], 4096 - np);
    assert_eq!(sc.sampling[0], Sampling::THINKING);
    assert_eq!(sc.seeds[0], Some(7));
    assert!(sc.cache_prompt[0]);
    let n = sc.emitted[0];
    // the scripted double reports no think-block boundary, so reasoning_tokens is 0 here; what
    // this checks is that the field is present and passes through from GenStats to usage.
    assert_eq!(
        v["usage"],
        json!({"prompt_tokens": np, "completion_tokens": n, "total_tokens": np + n,
               "prompt_tokens_details": {"cached_tokens": 0},
               "completion_tokens_details": {"reasoning_tokens": 0}})
    );
    let t = &v["timings"];
    assert_eq!(
        (t["prompt_n"].as_u64(), t["predicted_n"].as_u64()),
        (Some(np as u64), Some(n as u64))
    );
    assert_eq!(t["prompt_per_second"].as_f64(), Some(np as f64 / 0.5));
    assert_eq!(t["predicted_per_second"].as_f64(), Some(n as f64 / 0.25));
    // rounds 5, 7, 6, 9, 6.5 ms → sorted 5, 6, 6.5, 7, 9; p10 = 5 + 0.4 · 1, p90 = 7 + 0.6 · 2
    assert_eq!(t["rounds"], 5);
    let r = &t["round_ms"];
    let close =
        |k: &str, want: f64| assert!((r[k].as_f64().unwrap() - want).abs() < 1e-9, "{k}: {r}");
    for (k, want) in [
        ("min", 5.0),
        ("p10", 5.4),
        ("median", 6.5),
        ("p90", 8.2),
        ("max", 9.0),
    ] {
        close(k, want);
    }
    // host timeline, rounded to 0.1 µs, in the worker's order
    assert_eq!(t["host_us"], json!({"ple": 21.0, "trunk_wait": 4012.5}));
    assert_eq!(
        (t["ttft_ms"].as_f64(), t["total_ms"].as_f64()),
        (Some(500.0), Some(750.0))
    );
    assert_eq!(t["queue_ms"].as_f64(), Some(62.5));
    assert_eq!(
        (t["draft_n"].as_u64(), t["draft_n_accepted"].as_u64()),
        (Some(4), Some(3))
    );
}

#[tokio::test]
async fn thinking_off_and_explicit_sampling() {
    let Some(r) = rig(4096, "\n\nPlain answer.") else {
        return eprintln!("model absent, skipped");
    };
    for body in [
        json!({"messages": user("hi"), "reasoning_effort": "off"}),
        json!({"messages": user("hi"), "chat_template_kwargs": {"enable_thinking": false}}),
    ] {
        let (s, v) = chat(&r, body).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let m = &v["choices"][0]["message"];
        assert_eq!(m["content"], "Plain answer.");
        assert!(m.get("reasoning_content").is_none());
    }
    let (s, _) = chat(
        &r,
        json!({"messages": user("hi"), "reasoning_effort": "low", "temperature": 0, "top_p": 0.5,
               "top_k": 5, "min_p": 0.1, "seed": -1, "max_completion_tokens": 3}),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let sc = r.script.lock().unwrap();
    let off = Sampling::PLAIN;
    assert_eq!(
        (off.temp, off.top_p, off.top_k, off.present),
        (0.7, 0.8, 20, 1.5)
    );
    assert_eq!((sc.sampling[0], sc.sampling[1]), (off, off));
    assert_eq!(
        sc.sampling[2],
        Sampling {
            temp: 0.0,
            top_k: 5,
            top_p: 0.5,
            min_p: 0.1,
            ..Sampling::THINKING
        }
    );
    assert_eq!((sc.seeds[2], sc.max_tokens[2]), (None, 3));
    assert!(
        r.app
            .tok
            .decode(&sc.prompts[0])
            .ends_with(b"<think></think>")
    );
}

#[tokio::test]
async fn streaming_answer() {
    let Some(r) = rig(4096, ANSWER) else {
        return eprintln!("model absent, skipped");
    };
    let body =
        json!({"messages": user("hi"), "stream": true, "stream_options": {"include_usage": true}});
    let (s, b) = call(&r, "POST", "/v1/chat/completions", Some(body)).await;
    assert_eq!(s, StatusCode::OK, "{b}");
    let ev = events(&b);
    assert_eq!(ev.last().unwrap(), "[DONE]");
    let ev: Vec<Value> = ev[..ev.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    assert_eq!(
        ev[0]["choices"][0]["delta"],
        json!({"role": "assistant", "content": null})
    );
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut content_seen = false;
    for e in &ev[1..ev.len() - 2] {
        assert_eq!(e["object"], "chat.completion.chunk");
        assert_eq!(e["id"], ev[0]["id"]);
        let c = &e["choices"][0];
        assert!(c["finish_reason"].is_null());
        if let Some(t) = c["delta"]["reasoning_content"].as_str() {
            assert!(!content_seen, "reasoning after content");
            reasoning += t;
        }
        if let Some(t) = c["delta"]["content"].as_str() {
            content_seen = true;
            // Qwen Code would take such a delta for a cumulative snapshot and cut it
            assert!(content.is_empty() || !(t.len() > content.len() && t.starts_with(&content)));
            content += t;
        }
    }
    assert_eq!(reasoning, "Let me think — größer.");
    assert_eq!(content, "Hello, 世界! Done.");
    let last = &ev[ev.len() - 2];
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert_eq!(last["choices"][0]["delta"], json!({}));
    assert!(last["timings"]["predicted_per_second"].as_f64().unwrap() > 0.0);
    let usage = &ev[ev.len() - 1];
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(
        usage["usage"]["completion_tokens"].as_u64(),
        Some(r.script.lock().unwrap().emitted[0] as u64)
    );
}

#[tokio::test]
async fn stop_string_and_length() {
    let Some(r) = rig(
        4096,
        "plan STOP here</think>one two three STOP four five six seven eight",
    ) else {
        return eprintln!("model absent, skipped");
    };
    let (_, v) = chat(
        &r,
        json!({"messages": user("hi"), "stop": ["STOP", "never"]}),
    )
    .await;
    let c = &v["choices"][0];
    assert_eq!(c["message"]["reasoning_content"], "plan STOP here");
    assert_eq!(c["message"]["content"], "one two three ");
    assert_eq!(c["finish_reason"], "stop");
    // the generation was ended, not just the text
    assert!(r.script.lock().unwrap().cut[0]);

    let (_, v) = chat(
        &r,
        json!({"messages": user("hi"), "stop": "STOP", "max_tokens": 4}),
    )
    .await;
    let c = &v["choices"][0];
    assert_eq!(c["finish_reason"], "length");
    assert_eq!(c["message"]["content"], "");
    assert_eq!(v["usage"]["completion_tokens"], 4);
}

#[tokio::test]
async fn errors() {
    let Some(r) = rig(64, "x") else {
        return eprintln!("model absent, skipped");
    };
    let bad = |body: Value| async {
        let (s, v) = chat(&r, body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
        assert_eq!(v["error"]["code"], 400);
        v["error"]["message"].as_str().unwrap().to_string()
    };
    bad(json!({})).await;
    bad(json!({"messages": []})).await;
    bad(json!([1])).await;
    assert!(
        bad(json!({"messages": user("hi"), "reasoning_effort": "unknown"}))
            .await
            .contains("unknown")
    );
    bad(json!({"messages": user("hi"), "max_tokens": 0})).await;
    for key in ["max_tokens", "max_completion_tokens", "n_predict"] {
        bad(json!({"messages": user("hi"), key: 0.5})).await;
    }
    bad(json!({"messages": user("hi"), "temperature": 1e100})).await;
    bad(json!({"messages": user("hi"), "n": 2})).await;
    bad(json!({"messages": user("hi"), "stop": [1]})).await;
    bad(json!({"messages": user("hi"), "temperature": "hot"})).await;
    let img =
        json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]);
    assert!(bad(json!({"messages": img})).await.contains("image_url"));
    let (s, v) = chat(&r, json!({"messages": user(&"word ".repeat(100))})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(v["error"]["type"], "exceed_context_size_error");
    let (s, b) = call(&r, "POST", "/v1/chat/completions", None).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{b}");
    // nothing of this reached the engine
    assert!(r.script.lock().unwrap().prompts.is_empty());

    // engine failures before the first token: a status code, also for a streaming request
    for (f, code) in [
        (
            Failure::Unavailable("card busy".into()),
            StatusCode::SERVICE_UNAVAILABLE,
        ),
        (
            Failure::Internal("device lost".into()),
            StatusCode::INTERNAL_SERVER_ERROR,
        ),
    ] {
        r.script.lock().unwrap().fail = Some(f);
        for stream in [false, true] {
            let (s, v) = chat(&r, json!({"messages": user("hi"), "stream": stream})).await;
            assert_eq!(s, code, "{v}");
            assert_eq!(v["error"]["code"], code.as_u16());
        }
    }
    let (_, m) = call(&r, "GET", "/metrics", None).await;
    assert!(m.contains("amd_engine_request_failures_total 4\n"), "{m}");
    assert!(m.contains("amd_engine_requests_pending 0\n"), "{m}");
}

#[tokio::test]
async fn small_routes() {
    let Some(r) = rig(4096, "a b c") else {
        return eprintln!("model absent, skipped");
    };
    let text = "fn main() { println!(\"héllo\"); }<|im_end|>";
    let (s, b) = call(&r, "POST", "/tokenize", Some(json!({"content": text}))).await;
    assert_eq!(s, StatusCode::OK);
    let v: Value = serde_json::from_str(&b).unwrap();
    let ids: Vec<u32> = serde_json::from_value(v["tokens"].clone()).unwrap();
    assert_eq!(ids, r.app.tok.encode(text, true));
    assert_eq!(*ids.last().unwrap(), r.app.eog[0]);
    let (_, b) = call(
        &r,
        "POST",
        "/tokenize",
        Some(json!({"content": text, "parse_special": false, "with_pieces": true})),
    )
    .await;
    let v: Value = serde_json::from_str(&b).unwrap();
    let pieces: String = v["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["piece"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(pieces, text);
    assert!(v["tokens"].as_array().unwrap().len() > ids.len());
    let (_, b) = call(&r, "POST", "/detokenize", Some(json!({"tokens": ids}))).await;
    assert_eq!(serde_json::from_str::<Value>(&b).unwrap()["content"], text);
    let (s, _) = call(
        &r,
        "POST",
        "/detokenize",
        Some(json!({"tokens": [999999999]})),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);

    let req = json!({"messages": user("hi"), "reasoning_effort": "xhigh"});
    let (_, b) = call(&r, "POST", "/apply-template", Some(req)).await;
    let want = r
        .app
        .tpl
        .render(&user("hi"), None, Some(template::Effort::XHigh), true)
        .unwrap();
    assert_eq!(serde_json::from_str::<Value>(&b).unwrap()["prompt"], want);

    let (_, b) = call(&r, "GET", "/v1/models", None).await;
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["data"][0]["id"], "amd-engine");
    assert_eq!(v["data"][0]["meta"]["n_ctx"], 4096);
    assert!(v["data"][0]["meta"]["engine"].is_object());
    let (s, b) = call(&r, "GET", "/health", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&b).unwrap(),
        json!({"status": "ok", "loaded": false, "pending": 0})
    );
    let (s, _) = call(&r, "GET", "/", None).await;
    assert_eq!(s, StatusCode::OK);

    chat(&r, json!({"messages": user("hi")})).await;
    let (_, m) = call(&r, "GET", "/metrics", None).await;
    let n = r.script.lock().unwrap().emitted[0];
    assert!(m.contains("amd_engine_requests_total 1\n"), "{m}");
    assert!(
        m.contains(&format!("amd_engine_tokens_predicted_total {n}\n")),
        "{m}"
    );
    assert!(
        m.contains("amd_engine_draft_tokens_accepted_total 3\n"),
        "{m}"
    );
    // `<|image_pad|>` in text is a token like any other, with or without --mmproj
    let (s, v) = chat(&r, json!({"messages": user("what is <|image_pad|>?")})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let pad = r.app.tok.token_id("<|image_pad|>").unwrap();
    let sc = r.script.lock().unwrap();
    let last = sc.prompts.last().unwrap();
    assert_eq!(last.iter().filter(|&&t| t == pad).count(), 1);
}

#[tokio::test]
async fn unload_route() {
    let r = transport("ok");
    let (s, v) = call(&r, "POST", "/unload", None).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(
        serde_json::from_str::<Value>(&v).unwrap(),
        json!({"ok": true})
    );
    // the worker survived the unload and answers the next chat
    let (s, v) = chat(&r, json!({"messages": user("hi")})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(r.script.lock().unwrap().unloads, 1);
}

#[tokio::test]
async fn stopped_engine_is_unavailable_even_when_unloaded() {
    let r = transport("ok");
    r.app.stopped.store(true, Ordering::Release);
    for path in ["/health", "/"] {
        let (s, body) = call(&r, "GET", path, None).await;
        assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap(),
            json!({"status":"stopped", "loaded":false, "pending":0})
        );
    }
    assert_eq!(
        call(&r, "POST", "/unload", None).await.0,
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(r.script.lock().unwrap().unloads, 0);
}

/// The HTTP success response must wait for the worker to release the model.
#[tokio::test]
async fn unload_waits_for_worker_and_reports_worker_loss() {
    let (tx, rx) = std::sync::mpsc::channel::<Command>();
    let app = App::new(fixture::model(), 4096, tx, Arc::new(AtomicBool::new(true))).unwrap();
    let service = router(Arc::new(app));
    let post = || {
        service
            .clone()
            .oneshot(Request::post("/unload").body(Body::empty()).unwrap())
    };
    for success in [true, false] {
        let mut request = Box::pin(post());
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(request.as_mut().poll(&mut cx).is_pending());
        let Command::Unload { done, .. } = rx.try_recv().unwrap() else {
            panic!("expected an unload command");
        };
        if success {
            done.send(()).unwrap();
            assert_eq!(request.await.unwrap().status(), StatusCode::OK);
        } else {
            drop(done);
            assert_eq!(
                request.await.unwrap().status(),
                StatusCode::SERVICE_UNAVAILABLE
            );
        }
    }
    drop(rx);
    assert_eq!(
        post().await.unwrap().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
}

#[tokio::test]
async fn tool_calls() {
    let reply = "need the file\n</think>\n\nReading.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=lines>\n[1, 20]\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=run>\n</function>\n</tool_call>";
    let Some(r) = rig(4096, reply) else {
        return eprintln!("model absent, skipped");
    };
    let tools = json!([
        {"type": "function", "function": {"name": "read_file", "description": "Read", "parameters": {"type": "object",
            "properties": {"path": {"type": "string"}, "lines": {"type": "array", "items": {"type": "integer"}}}}}},
        {"type": "function", "function": {"name": "run", "parameters": {"type": "object", "properties": {}}}}
    ]);
    let (s, v) = chat(&r, json!({"messages": user("hi"), "tools": tools})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let c = &v["choices"][0];
    assert_eq!(c["finish_reason"], "tool_calls");
    let m = &c["message"];
    assert_eq!(m["reasoning_content"], "need the file");
    assert_eq!(m["content"], "Reading.");
    let calls = m["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(calls[0]["function"]["name"], "read_file");
    let args: Value =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"path": "src/main.rs", "lines": [1, 20]}));
    assert_eq!(
        calls[1]["function"],
        json!({"name": "run", "arguments": "{}"})
    );
    assert_ne!(calls[0]["id"], calls[1]["id"]);

    // the answer as history renders back to what the model wrote (but for the trimmed whitespace):
    // the next request's prompt continues the sequence the decoder holds up to the first trim
    let mut msgs = user("hi").as_array().unwrap().clone();
    msgs.push(m.clone());
    msgs.push(json!({"role": "tool", "tool_call_id": calls[0]["id"], "content": "fn main() {}"}));
    msgs.push(json!({"role": "tool", "tool_call_id": calls[1]["id"], "content": "ok"}));
    let (s, v2) = chat(&r, json!({"messages": msgs, "tools": tools})).await;
    assert_eq!(s, StatusCode::OK, "{v2}");
    {
        let sc = r.script.lock().unwrap();
        let first = r.app.tok.decode(&sc.prompts[0]);
        let second = String::from_utf8(r.app.tok.decode(&sc.prompts[1])).unwrap();
        let turn = second[first.len()..].split("<|im_end|>").next().unwrap();
        assert_eq!(
            turn,
            reply.replacen("\n</think>\n\nReading.\n\n", "</think>Reading.", 1)
        );
    }

    // streaming: a call starts with its index, id and name; its arguments follow in pieces
    let body = json!({"messages": user("hi"), "tools": tools, "stream": true});
    let (_, b) = call(&r, "POST", "/v1/chat/completions", Some(body)).await;
    let ev: Vec<Value> = events(&b)
        .iter()
        .filter(|e| *e != "[DONE]")
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    let frags: Vec<&Value> = ev
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["tool_calls"].as_array())
        .flatten()
        .collect();
    let starts: Vec<&&Value> = frags.iter().filter(|f| !f["id"].is_null()).collect();
    assert_eq!(starts.len(), 2);
    assert!(frags.len() > 2, "{frags:?}");
    assert_eq!(
        (starts[0]["index"].as_u64(), starts[1]["index"].as_u64()),
        (Some(0), Some(1))
    );
    assert_eq!(starts[0]["function"]["name"], "read_file");
    assert_eq!(starts[1]["function"]["name"], "run");
    assert_ne!(starts[0]["id"], starts[1]["id"]);
    let args = |i: u64| -> String {
        frags
            .iter()
            .filter(|f| f["index"].as_u64() == Some(i))
            .map(|f| f["function"]["arguments"].as_str().unwrap())
            .collect()
    };
    assert_eq!(
        serde_json::from_str::<Value>(&args(0)).unwrap(),
        json!({"path": "src/main.rs", "lines": [1, 20]})
    );
    assert_eq!(args(1), "{}");
    // only the first fragment of a call names it
    assert!(
        frags
            .iter()
            .filter(|f| f["id"].is_null())
            .all(|f| f["function"]["name"].is_null() && f["type"].is_null())
    );
    assert!(frags[0]["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(
        ev.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls"
    );

    // with tool_choice none the same text is content
    let body = json!({"messages": user("hi"), "tools": tools, "tool_choice": "none"});
    let (_, v) = chat(&r, body).await;
    let c = &v["choices"][0];
    assert_eq!(c["finish_reason"], "stop");
    assert!(
        c["message"]["content"]
            .as_str()
            .unwrap()
            .contains("<function=read_file>")
    );
    assert!(c["message"].get("tool_calls").is_none());
}

/// TODO S4: a tool call that closes inside a speculation round — the round hands over 1 … 4 tokens at
/// once, so `</tool_call>` and the end-of-generation token land at every position inside a group.
/// Both answer shapes must give the same call.
#[tokio::test]
async fn tool_call_inside_a_round() {
    let Some(r) = rig(4096, "") else {
        return eprintln!("model absent, skipped");
    };
    let tools = json!([{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object",
        "properties": {"path": {"type": "string"}}}}}]);
    for round in 1..=4 {
        for pad in 0..4 {
            let reply = format!(
                "look\n</think>\n\n{}Reading.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n</function>\n</tool_call>",
                "so ".repeat(pad)
            );
            {
                let mut sc = r.script.lock().unwrap();
                sc.reply = reply;
                sc.round = round;
            }
            let case = format!("round {round}, pad {pad}");
            let (s, v) = chat(&r, json!({"messages": user("hi"), "tools": tools})).await;
            assert_eq!(s, StatusCode::OK, "{case}: {v}");
            let c = &v["choices"][0];
            assert_eq!(c["finish_reason"], "tool_calls", "{case}");
            assert_eq!(
                c["message"]["content"],
                format!("{}Reading.", "so ".repeat(pad)),
                "{case}"
            );
            let calls = c["message"]["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 1, "{case}");
            assert_eq!(calls[0]["function"]["name"], "read_file", "{case}");
            let args: Value =
                serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(args, json!({"path": "src/main.rs"}), "{case}");

            let body = json!({"messages": user("hi"), "tools": tools, "stream": true});
            let (_, b) = call(&r, "POST", "/v1/chat/completions", Some(body)).await;
            let ev: Vec<Value> = events(&b)
                .iter()
                .filter(|e| *e != "[DONE]")
                .map(|e| serde_json::from_str(e).unwrap())
                .collect();
            let frags: Vec<&Value> = ev
                .iter()
                .filter_map(|e| e["choices"][0]["delta"]["tool_calls"].as_array())
                .flatten()
                .collect();
            assert_eq!(
                frags.iter().filter(|f| !f["id"].is_null()).count(),
                1,
                "{case}"
            );
            let streamed: String = frags
                .iter()
                .map(|f| f["function"]["arguments"].as_str().unwrap_or(""))
                .collect();
            assert_eq!(
                serde_json::from_str::<Value>(&streamed).unwrap(),
                args,
                "{case}"
            );
            assert_eq!(
                ev.last().unwrap()["choices"][0]["finish_reason"],
                "tool_calls",
                "{case}"
            );
        }
    }
    r.script.lock().unwrap().round = 0;
}

/// What Qwen Code sends: content parts, the nested effort, more `max_tokens` than fits, thinking
/// switched off for side queries, and a forced call for its JSON queries.
#[tokio::test]
async fn qwen_code_requests() {
    let reply = "<parameter=title>\nFix the parser\n</parameter>\n<parameter=score>\n3\n</parameter>\n</function>\n</tool_call>";
    let Some(r) = rig(4096, reply) else {
        return eprintln!("model absent, skipped");
    };
    let parts = json!([
        {"role": "system", "content": "You are Qwen Code."},
        {"role": "user", "content": [{"type": "text", "text": "name this session"}]}
    ]);
    let tools = json!([{"type": "function", "function": {"name": "respond_in_schema", "description": "Answer",
        "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "score": {"type": "integer"}}}}}]);
    let (s, v) = chat(
        &r,
        json!({"model": "qwen4-35b-amd-engine", "messages": parts, "tools": tools, "tool_choice": "required",
               "stream": false, "max_tokens": 64000, "chat_template_kwargs": {"enable_thinking": false},
               "reasoning_effort": "high", "presence_penalty": 1.5}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let c = &v["choices"][0];
    assert_eq!(c["finish_reason"], "tool_calls");
    assert!(c["message"]["content"].is_null());
    let f = &c["message"]["tool_calls"][0]["function"];
    assert_eq!(f["name"], "respond_in_schema");
    let args: Value = serde_json::from_str(f["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"title": "Fix the parser", "score": 3}));
    {
        let sc = r.script.lock().unwrap();
        let prompt = String::from_utf8(r.app.tok.decode(&sc.prompts[0])).unwrap();
        assert!(
            prompt.contains("<|im_start|>user\nname this session<|im_end|>"),
            "{prompt}"
        );
        // thinking off wins over the effort; the call is started for the model
        assert!(
            prompt.ends_with("<think></think><tool_call>\n<function=respond_in_schema>\n"),
            "{prompt}"
        );
        assert_eq!(sc.max_tokens[0], 4096 - sc.prompts[0].len());
    }

    // Both top-level and nested medium select the same template setting.
    let (s, _) = chat(&r, json!({"messages": parts, "reasoning_effort": "medium"})).await;
    assert_eq!(s, StatusCode::OK);
    {
        let sc = r.script.lock().unwrap();
        let prompt = String::from_utf8(r.app.tok.decode(sc.prompts.last().unwrap())).unwrap();
        assert!(
            prompt.contains("Reasoning effort is set to high."),
            "{prompt}"
        );
    }
    // with thinking the prompt is left alone, and the nested effort arrives in the template
    for (effort, text) in [("medium", "high"), ("low", "low")] {
        let body = json!({"messages": parts, "tools": tools, "tool_choice": "auto", "reasoning": {"effort": effort}});
        let (s, _) = chat(&r, body).await;
        assert_eq!(s, StatusCode::OK);
        let sc = r.script.lock().unwrap();
        let prompt = String::from_utf8(r.app.tok.decode(sc.prompts.last().unwrap())).unwrap();
        assert!(prompt.ends_with("<think>"), "{prompt}");
        assert!(
            prompt.contains(&format!("Reasoning effort is set to {text}.")),
            "{prompt}"
        );
    }
    for choice in [
        json!("required"),
        json!({"type":"function","function":{"name":"respond_in_schema"}}),
    ] {
        let body =
            json!({"messages":parts,"tools":tools,"reasoning_effort":"high","tool_choice":choice});
        assert_eq!(chat(&r, body).await.0, StatusCode::OK);
        let sc = r.script.lock().unwrap();
        let prompt = String::from_utf8(r.app.tok.decode(sc.prompts.last().unwrap())).unwrap();
        assert!(
            prompt.ends_with("<think></think><tool_call>\n<function=respond_in_schema>\n"),
            "{prompt}"
        );
    }
    let body = json!({"messages": parts, "tools": tools,
                      "tool_choice": {"type": "function", "function": {"name": "nope"}}});
    assert_eq!(chat(&r, body).await.0, StatusCode::BAD_REQUEST);
}

/// A streaming request that waits (queue, load, a long prompt) is answered at once; what goes wrong
/// later is reported inside the stream.
#[tokio::test]
async fn stream_starts_before_the_engine() {
    let Some(r) = rig_wait(4096, "\n\nfine", Duration::ZERO) else {
        return eprintln!("model absent, skipped");
    };
    r.script.lock().unwrap().pace = Duration::from_millis(20);
    let body = json!({"messages": user("hi"), "stream": true, "reasoning_effort": "off"});
    let (s, b) = call(&r, "POST", "/v1/chat/completions", Some(body.clone())).await;
    assert_eq!(s, StatusCode::OK);
    let ev = events(&b);
    assert_eq!(ev.last().unwrap(), "[DONE]");
    let text: String = ev[..ev.len() - 1]
        .iter()
        .filter_map(|e| {
            serde_json::from_str::<Value>(e).unwrap()["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_string)
        })
        .collect();
    assert_eq!(text, "fine");

    r.script.lock().unwrap().fail = Some(Failure::Unavailable("card busy".into()));
    // the scripted worker fails at once, so give the handler no chance to see it before it answers
    let (s, b) = call(&r, "POST", "/v1/chat/completions", Some(body)).await;
    if s == StatusCode::OK {
        let ev = events(&b);
        let last: Value = serde_json::from_str(ev.last().unwrap()).unwrap();
        assert_eq!(last["error"]["code"], 503, "{b}");
    } else {
        assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
    }
}

/// A client that goes away ends its generation, for both answer shapes, and the queue moves on.
#[tokio::test]
async fn disconnect_cancels() {
    let Some(r) = rig(4096, &"word ".repeat(400)) else {
        return eprintln!("model absent, skipped");
    };
    r.script.lock().unwrap().pace = Duration::from_millis(5);
    for stream in [true, false] {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .body(Body::from(
                json!({"messages": user("hi"), "stream": stream, "reasoning_effort": "off"})
                    .to_string(),
            ))
            .unwrap();
        let fut = r.router.clone().oneshot(req);
        if stream {
            let mut body = fut.await.unwrap().into_body();
            let first = body.frame().await.unwrap().unwrap();
            assert!(first.into_data().unwrap().starts_with(b"data: "));
            drop(body);
        } else {
            // the connection closes while the handler waits for the answer
            assert!(
                tokio::time::timeout(Duration::from_millis(60), fut)
                    .await
                    .is_err()
            );
        }
    }
    // a third request waits for both and is answered in full
    r.script.lock().unwrap().pace = Duration::ZERO;
    let (s, v) = chat(
        &r,
        json!({"messages": user("hi"), "reasoning_effort": "off"}),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    let sc = r.script.lock().unwrap();
    assert_eq!(sc.cut, [true, true, false]);
    assert_eq!(r.app.metrics.disconnected.load(Ordering::Relaxed), 2);
    assert_eq!(r.app.metrics.failures.load(Ordering::Relaxed), 0);
    assert_eq!(r.app.metrics.pending.load(Ordering::Relaxed), 0);
    assert!(
        sc.emitted[0] < 100 && sc.emitted[1] < 100,
        "{:?}",
        sc.emitted
    );
    assert_eq!(
        sc.emitted[2],
        r.app.tok.encode(&"word ".repeat(400), true).len() + 1
    );
}

/// TODO 8.2: the penalties of the request and the model card's presence penalty without thinking.
#[tokio::test]
async fn penalties() {
    let Some(r) = rig(4096, "</think>ok") else {
        return eprintln!("model absent, skipped");
    };
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]);
    for body in [
        json!({"messages": user("hi")}),
        json!({"messages": user("hi"), "reasoning_effort": "off"}),
        // a forced call is structure, not prose: no default penalty
        json!({"messages": user("hi"), "reasoning_effort": "off", "tools": tools, "tool_choice": "required"}),
        json!({"messages": user("hi"), "reasoning_effort": "off", "tools": tools, "tool_choice": "required",
               "presence_penalty": 0.5}),
        json!({"messages": user("hi"), "presence_penalty": 1.5, "frequency_penalty": 0.25,
               "repeat_penalty": 1.1, "repeat_last_n": 32}),
        json!({"messages": user("hi"), "reasoning_effort": "off", "presence_penalty": 0, "repeat_last_n": -1}),
        json!({"messages": user("hi"), "reasoning_effort": "off", "repeat_last_n": 0}),
        json!({"messages": user("hi"), "repeat_last_n": 4096, "presence_penalty": null}),
    ] {
        let (s, v) = chat(&r, body).await;
        assert_eq!(s, StatusCode::OK, "{v}");
    }
    let (s, v) = chat(
        &r,
        json!({"messages": user("hi"), "presence_penalty": "high"}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    let sc = r.script.lock().unwrap();
    let pen = |i: usize| {
        let s = sc.sampling[i];
        (s.repeat, s.freq, s.present, s.last_n)
    };
    assert_eq!(sc.sampling.len(), 8);
    assert_eq!(pen(0), (1.0, 0.0, 0.0, 64));
    assert_eq!(pen(1), (1.0, 0.0, 1.5, 64));
    assert_eq!(pen(2), (1.0, 0.0, 0.0, 64));
    assert_eq!(pen(3), (1.0, 0.0, 0.5, 64));
    assert_eq!(pen(4), (1.1, 0.25, 1.5, 32));
    assert_eq!(pen(5), (1.0, 0.0, 0.0, 64));
    assert_eq!(pen(6), (1.0, 0.0, 1.5, 0));
    assert_eq!(pen(7), (1.0, 0.0, 0.0, 64));
}

/// TODO 8.2: an answer sent back as history renders to the text the model produced (apart from the
/// whitespace around reasoning and content, which the template trims), in every later turn — so the
/// next request finds its prefix in the decoder.
#[tokio::test]
async fn preserved_thinking_round_trip() {
    let reply =
        "\nFirst thought.\n\n  indented second \n</think>\n\nThe answer:\n\n```\ncode\n```\n";
    let kept = "<think>First thought.\n\n  indented second</think>The answer:\n\n```\ncode\n```<|im_end|>\n";
    let Some(r) = rig(4096, reply) else {
        return eprintln!("model absent, skipped");
    };
    // prompt i as text; `usize::MAX` = the last one
    let text = |r: &Rig, i: usize| {
        let sc = r.script.lock().unwrap();
        let i = i.min(sc.prompts.len() - 1);
        String::from_utf8(r.app.tok.decode(&sc.prompts[i])).unwrap()
    };
    // turn 1, both answer shapes
    let (s, v) = chat(&r, json!({"messages": user("one")})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let m1 = v["choices"][0]["message"].clone();
    assert_eq!(
        m1["reasoning_content"],
        "First thought.\n\n  indented second"
    );
    // (the end of the content goes out as it came; the template trims it)
    assert_eq!(m1["content"], "The answer:\n\n```\ncode\n```\n");
    let (s, b) = call(
        &r,
        "POST",
        "/v1/chat/completions",
        Some(json!({"messages": user("one"), "stream": true})),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let (mut reasoning, mut content) = (String::new(), String::new());
    for e in events(&b).iter().filter(|e| *e != "[DONE]") {
        let e: Value = serde_json::from_str(e).unwrap();
        let d = &e["choices"][0]["delta"];
        reasoning += d["reasoning_content"].as_str().unwrap_or("");
        content += d["content"].as_str().unwrap_or("");
    }
    assert_eq!(
        (reasoning.as_str(), content.as_str()),
        (
            m1["reasoning_content"].as_str().unwrap(),
            m1["content"].as_str().unwrap()
        )
    );
    let p1 = text(&r, 0);
    assert!(p1.ends_with("<|im_start|>assistant\n<think>"));

    // turn 2: the history as a client keeps it (the streamed parts; `reasoning` is the other name
    // clients use for the field)
    for key in ["reasoning_content", "reasoning"] {
        let mut a1 = json!({"role": "assistant", "content": content});
        a1[key] = json!(reasoning);
        let msgs =
            json!([{"role": "user", "content": "one"}, a1, {"role": "user", "content": "two"}]);
        let (s, v) = chat(&r, json!({"messages": msgs})).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let p2 = text(&r, usize::MAX);
        let tail = "<|im_start|>user\ntwo<|im_end|>\n<|im_start|>assistant\n<think>";
        assert_eq!(
            p2,
            format!("{p1}{}{tail}", &kept["<think>".len()..]),
            "{key}"
        );
    }

    // turn 3: the first answer's thinking is still there behind a second one, and a tool turn
    let msgs = json!([
        {"role": "user", "content": "one"},
        m1,
        {"role": "user", "content": "two"},
        {"role": "assistant", "reasoning_content": "again", "content": null, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
    ]);
    let (s, v) = chat(&r, json!({"messages": msgs})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let p3 = text(&r, usize::MAX);
    assert!(p3.contains(kept), "{p3}");
    assert!(
        p3.contains("<think>again</think><tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call><|im_end|>\n"),
        "{p3}"
    );
    // the token prefix of turn 1 is the prefix of every later prompt
    let sc = r.script.lock().unwrap();
    for p in &sc.prompts[2..] {
        assert_eq!(p[..sc.prompts[0].len()], sc.prompts[0][..]);
    }
}

/// TODO 8.2: a conversation that ends in an assistant message is continued (llama-server's
/// `continue_final_message` and its assistant prefill).
#[tokio::test]
async fn continue_final_message() {
    let Some(r) = rig(4096, " 42.") else {
        return eprintln!("model absent, skipped");
    };
    let conv = |last: Value| json!([{"role": "user", "content": "q"}, last]);
    let prompt = |r: &Rig| {
        String::from_utf8(
            r.app
                .tok
                .decode(r.script.lock().unwrap().prompts.last().unwrap()),
        )
        .unwrap()
    };
    const HEAD: &str = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n";

    // content: the answer goes on behind it, its leading space included
    let last = json!({"role": "assistant", "content": "The answer is"});
    for body in [
        json!({"messages": conv(last.clone())}),
        json!({"messages": conv(last.clone()), "continue_final_message": true, "add_generation_prompt": false}),
        json!({"messages": conv(json!({"role": "assistant", "content": [{"type": "text", "text": "The answer is"}]}))}),
    ] {
        let (s, v) = chat(&r, body).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let m = &v["choices"][0]["message"];
        assert_eq!(m["content"], " 42.");
        assert!(m.get("reasoning_content").is_none());
        assert!(prompt(&r).ends_with(&format!("{HEAD}<think></think>The answer is")));
    }
    assert_eq!(r.script.lock().unwrap().sampling[0], Sampling::THINKING);
    // with reasoning before it
    let both = json!({"role": "assistant", "reasoning_content": "hm", "content": "The answer is"});
    let (s, v) = chat(&r, json!({"messages": conv(both.clone())})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(prompt(&r).ends_with(&format!("{HEAD}<think>hm</think>The answer is")));
    // ... or the reasoning itself, when asked for or when there is nothing else
    r.script.lock().unwrap().reply = " so.\n</think>\n\nDone.".into();
    for body in [
        json!({"messages": conv(both), "continue_final_message": "reasoning_content", "add_generation_prompt": false}),
        json!({"messages": conv(json!({"role": "assistant", "content": "", "reasoning_content": "hm"}))}),
    ] {
        let (s, v) = chat(&r, body).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let m = &v["choices"][0]["message"];
        assert_eq!(
            (&m["reasoning_content"], &m["content"]),
            (&json!(" so."), &json!("Done."))
        );
        assert!(prompt(&r).ends_with(&format!("{HEAD}<think>hm")));
    }
    // thinking off: the same turn opening, the non-thinking sampling
    r.script.lock().unwrap().reply = " 42.".into();
    let (s, v) = chat(
        &r,
        json!({"messages": conv(last.clone()), "reasoning_effort": "off"}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["choices"][0]["message"]["content"], " 42.");
    let p = prompt(&r);
    assert!(p.ends_with(&format!("{HEAD}<think></think>The answer is")));
    assert!(p.contains("Reasoning effort is set to off."));
    assert_eq!(
        *r.script.lock().unwrap().sampling.last().unwrap(),
        Sampling::PLAIN
    );
    // an empty assistant message: nothing to continue but the turn
    let (s, v) = chat(
        &r,
        json!({"messages": conv(json!({"role": "assistant", "content": ""}))}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(prompt(&r).ends_with(&format!("{HEAD}<think>")));
    // the same prompt as /apply-template gives
    let (s, b) = call(
        &r,
        "POST",
        "/apply-template",
        Some(json!({"messages": conv(last.clone())})),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let v: Value = serde_json::from_str(&b).unwrap();
    assert!(
        v["prompt"]
            .as_str()
            .unwrap()
            .ends_with("</think>The answer is")
    );

    let n = r.script.lock().unwrap().prompts.len();
    for (body, what) in [
        (
            json!({"messages": conv(last.clone()), "continue_final_message": true}),
            "add_generation_prompt",
        ),
        (
            json!({"messages": conv(last.clone()), "continue_final_message": "tool_calls", "add_generation_prompt": false}),
            "must be",
        ),
        (
            json!({"messages": user("q"), "continue_final_message": true, "add_generation_prompt": false}),
            "assistant message",
        ),
        (
            json!({"messages": [{"role": "user", "content": "q"}, last.clone(), last.clone()]}),
            "2 or more",
        ),
        (
            json!({"messages": conv(json!({"role": "assistant", "content": "x", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "f", "arguments": {}}}]}))}),
            "tool calls",
        ),
    ] {
        let (s, v) = chat(&r, body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
        assert!(
            v["error"]["message"].as_str().unwrap().contains(what),
            "{v}"
        );
    }
    assert_eq!(r.script.lock().unwrap().prompts.len(), n);
}

/// The continued prompts must equal llama-server's `/apply-template` (the reference server of the
/// template tests: CPU build-ref with `--jinja` on 127.0.0.1:8799; skipped without it), and what it
/// refuses must be refused here.
#[tokio::test]
async fn continuation_equals_llama_server() {
    let reference = |body: &Value| -> Option<Result<String, String>> {
        let mut r = ureq::post("http://127.0.0.1:8799/apply-template")
            .config()
            .http_status_as_error(false)
            .build()
            .send_json(body)
            .ok()?;
        let v: Value = r.body_mut().read_json().ok()?;
        Some(match v.get("prompt").and_then(Value::as_str) {
            Some(p) => Ok(p.to_string()),
            None => Err(v.to_string()),
        })
    };
    let Some(r) = rig(4096, "x") else {
        return eprintln!("model absent, skipped");
    };
    if reference(&json!({"messages": user("x")})).is_none() {
        return eprintln!("reference server absent, skipped");
    }
    let conv = |last: Value| json!([{"role": "user", "content": "q"}, last]);
    let content = json!({"role": "assistant", "content": "The answer is"});
    let think =
        json!({"role": "assistant", "content": "", "reasoning_content": " Let me see.\nFirst"});
    // llama-server wants the key (`null` will do): reasoning alone is refused
    let bare = json!({"role": "assistant", "reasoning_content": " Let me see.\nFirst"});
    let null = json!({"role": "assistant", "content": null, "reasoning_content": "hm"});
    let both =
        json!({"role": "assistant", "reasoning_content": "hm ", "content": " The answer is "});
    let parts = json!({"role": "assistant", "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]});
    let calls = json!({"role": "assistant", "content": "x", "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "f", "arguments": {}}}]});
    let explicit = |last: &Value, how: Value| json!({"messages": conv(last.clone()), "continue_final_message": how, "add_generation_prompt": false});
    let mut bad = 0;
    for body in [
        json!({"messages": conv(content.clone())}),
        json!({"messages": conv(content.clone()), "reasoning_effort": "off"}),
        json!({"messages": conv(content.clone()), "reasoning_effort": "xhigh"}),
        json!({"messages": conv(think.clone())}),
        json!({"messages": conv(both.clone())}),
        json!({"messages": conv(parts)}),
        explicit(&content, json!(true)),
        explicit(&both, json!("reasoning_content")),
        explicit(&both, json!("content")),
        explicit(&think, json!("content")),
        explicit(&content, json!("reasoning_content")),
        explicit(&content, json!(false)),
        // refused by both
        json!({"messages": conv(content.clone()), "continue_final_message": true}),
        explicit(&content, json!("tool_calls")),
        json!({"messages": [{"role": "user", "content": "q"}, content, both]}),
        json!({"messages": conv(calls)}),
        json!({"messages": conv(bare.clone())}),
        explicit(&bare, json!("content")),
        json!({"messages": [{"role": "user"}]}),
        // accepted by both
        json!({"messages": conv(null)}),
    ] {
        let want = reference(&body).unwrap();
        let (s, b) = call(&r, "POST", "/apply-template", Some(body.clone())).await;
        let v: Value = serde_json::from_str(&b).unwrap();
        let same = match (&want, v["prompt"].as_str()) {
            (Ok(w), Some(p)) => w == p,
            (Err(_), None) => s == StatusCode::BAD_REQUEST,
            _ => false,
        };
        if !same {
            bad += 1;
            println!("DIFFERENT for {body}\n  llama-server: {want:?}\n  here ({s}): {v}");
        }
    }
    assert_eq!(bad, 0);
}

/// The benchmark workloads of `bench/workloads/` (TODO B3) as `bench-endpoint` sends them: captured
/// Qwen Code requests replayed with the protocol's sampling over them, and the near-128K prompt, all at
/// the testing context of 131072; `long250k` (TODO T4) at the Qwen Code route's 262144. Each must be
/// accepted and leave the full 512 tokens to generate.
#[tokio::test]
async fn bench_workloads() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/workloads");
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json" || e == "txt"))
        .collect();
    names.sort();
    assert!(names.len() >= 4, "{names:?}");
    let (big, small): (Vec<_>, Vec<_>) = names
        .into_iter()
        .partition(|p| p.file_stem().is_some_and(|s| s == "long250k"));
    for (ctx, names) in [(131072, small), (262144, big)] {
        let Some(r) = rig(ctx, "<think>\nok\n</think>\n\nDone.") else {
            return eprintln!("model absent, skipped");
        };
        bench_workloads_at(&r, &names).await;
    }
}

async fn bench_workloads_at(r: &Rig, names: &[std::path::PathBuf]) {
    for (i, path) in names.iter().enumerate() {
        let text = std::fs::read_to_string(path).unwrap();
        let replay = path.extension().unwrap() == "json";
        let mut b = if replay {
            serde_json::from_str(&text).unwrap()
        } else {
            json!({"messages": user(&text)})
        };
        let o = b.as_object_mut().unwrap();
        for k in ["_workload", "stream", "stream_options"] {
            o.remove(k);
        }
        for (k, v) in [
            ("model", json!("amd-engine")),
            ("max_tokens", json!(512)),
            ("temperature", json!(1.0)),
            ("top_p", json!(0.95)),
            ("top_k", json!(20)),
            ("seed", json!(1)),
            ("cache_prompt", json!(false)),
        ] {
            o.insert(k.into(), v);
        }
        let (s, v) = chat(r, b).await;
        assert_eq!(s, StatusCode::OK, "{}: {v}", path.display());
        let sc = r.script.lock().unwrap();
        let prompt = String::from_utf8(r.app.tok.decode(&sc.prompts[i])).unwrap();
        println!(
            "{}: {} prompt tokens",
            path.file_name().unwrap().to_string_lossy(),
            sc.prompts[i].len()
        );
        assert_eq!(sc.max_tokens[i], 512, "{}", path.display());
        assert_eq!(sc.seeds[i], Some(1));
        assert!(!sc.cache_prompt[i]);
        // thinking on (the captured `enable_thinking: true` / the template default)
        let tail = &prompt[prompt.floor_char_boundary(prompt.len().saturating_sub(80))..];
        assert!(
            prompt.trim_end().ends_with("<think>"),
            "{}: {tail:?}",
            path.display()
        );
        if replay {
            assert!(prompt.contains("<tools>"), "{}", path.display());
            assert!(
                prompt.contains("<|im_start|>system\nYou are"),
                "{}",
                path.display()
            );
        }
    }
}

/// A PNG of `w × h` pixels (a gradient with a marker of `seed`) as a data: URI.
fn png_uri(w: u32, h: u32, seed: u8) -> String {
    let img = image::RgbImage::from_fn(w, h, |x, y| {
        image::Rgb([(x * 255 / w) as u8, (y * 255 / h) as u8, seed])
    });
    let mut png = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .unwrap();
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::from("data:image/png;base64,");
    for c in png.chunks(3) {
        let n = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            out.push(if i <= c.len() {
                T[(n >> (18 - 6 * i)) as usize & 63] as char
            } else {
                '='
            });
        }
    }
    out
}

fn image_part(uri: &str) -> Value {
    json!({"type": "image_url", "image_url": {"url": uri}})
}

#[tokio::test]
async fn image_limit_resets_after_a_reply_and_preserves_history() {
    let Some(r) = rig_vision(32768, "ok", (1024, 1024)) else {
        return;
    };
    let image = image_part(&png_uri(32, 32, 1));
    let full = json!({"role":"user", "content":vec![image.clone(); 16]});
    let next = json!({"role":"user", "content":[image]});
    let (s, v) = chat(&r, json!({"messages":[full, next]})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert!(v["error"]["message"].as_str().unwrap().contains("per turn"));
    let (s, v) = chat(
        &r,
        json!({"messages":[full, {"role":"assistant", "content":"ok"}, next]}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(
        v["usage"]["prompt_tokens_details"]["image_tokens"],
        17 * 1024
    );
    let script = r.script.lock().unwrap();
    let images = &script.images[0];
    assert_eq!(images.len(), 17);
    assert!(images.windows(2).all(|pair| pair[0].0 + 1024 <= pair[1].0));
    assert_eq!(images[0].2, images[16].2);
}

#[tokio::test]
async fn image_rounding_and_strict_budget() {
    let one =
        |w, h| json!({"messages": [{"role": "user", "content": [image_part(&png_uri(w, h, 5))]}]});
    for strict in [false, true] {
        let Some(r) = rig_vision_mode(8192, "OK", (1024, 1024), strict) else {
            return eprintln!("model or projector absent, skipped");
        };
        for w in [1360, 1361] {
            let expected = if strict || w == 1361 { 1008 } else { 1075 };
            let mut body = one(w, 768);
            let (s, preview) = call(&r, "POST", "/apply-template", Some(body.clone())).await;
            assert_eq!(s, StatusCode::OK, "{preview}");
            assert_eq!(
                serde_json::from_str::<Value>(&preview).unwrap()["image_tokens"],
                expected
            );
            body["stream"] = json!(true);
            body["stream_options"] = json!({"include_usage": true});
            let (s, reply) = call(&r, "POST", "/v1/chat/completions", Some(body)).await;
            assert_eq!(s, StatusCode::OK, "{reply}");
            let chunks = events(&reply);
            let last: Value = serde_json::from_str(&chunks[chunks.len() - 2]).unwrap();
            let details = &last["usage"]["prompt_tokens_details"];
            assert_eq!(details["image_tokens"], expected);
            let sc = r.script.lock().unwrap();
            assert_eq!(sc.images.last().unwrap()[0].1.tokens(), expected);
            assert_eq!(
                last["usage"]["prompt_tokens"],
                sc.prompts.last().unwrap().len()
            );
        }
        if strict {
            let (s, err) = chat(&r, one(1025, 1)).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{err}");
            assert!(
                err["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("aspect ratio")
            );
            assert_eq!(r.script.lock().unwrap().prompts.len(), 2);
        }
    }
}

/// TODO V7: image parts become cells of `<|image_pad|>` between `<|vision_start|>` and `<|vision_end|>`,
/// in message order, with the grid of the preprocessed image and an id of its content.
#[tokio::test]
async fn images() {
    let Some(r) = rig_vision(8192, "A gradient.", (8, 4096)) else {
        return;
    };
    let (a, b) = (png_uri(320, 160, 1), png_uri(100, 60, 2));
    let msgs = json!([
        {"role": "user", "content": [image_part(&a), {"type": "text", "text": "and"}, image_part(&b), {"type": "text", "text": "Compare them."}]},
    ]);
    let (s, v) = chat(&r, json!({"messages": msgs})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["timings"]["image_n"], 2);
    assert_eq!(v["usage"]["prompt_tokens_details"]["image_tokens"], 62);
    let id = |t: &str| r.app.tok.token_id(t).unwrap();
    let (pad, start, end) = (
        id("<|image_pad|>"),
        id("<|vision_start|>"),
        id("<|vision_end|>"),
    );
    let (prompt, images) = {
        let sc = r.script.lock().unwrap();
        (sc.prompts[0].clone(), sc.images[0].clone())
    };
    // 320 × 160 → 10 × 5 cells; 100 × 60 is below 8 tokens' pixels → 128 × 96 → 4 × 3
    assert_eq!(images.len(), 2);
    assert_eq!((images[0].1.nx, images[0].1.ny), (10, 5));
    assert_eq!((images[1].1.nx, images[1].1.ny), (4, 3));
    assert_ne!(images[0].2, images[1].2);
    for (at, g, _) in &images {
        let n = g.tokens() as usize;
        assert_eq!(prompt[at - 1], start);
        assert!(prompt[*at..at + n].iter().all(|&t| t == pad));
        assert_eq!(prompt[at + n], end);
    }
    assert_eq!(prompt.iter().filter(|&&t| t == pad).count(), 50 + 12);
    assert_eq!(v["usage"]["prompt_tokens"], prompt.len());
    // the same picture again: the same id (what the engine's cache and the session go by)
    let again = json!([{"role": "user", "content": [image_part(&a)]}]);
    chat(&r, json!({"messages": again})).await;
    assert_eq!(r.script.lock().unwrap().images[1][0].2, images[0].2);
    // The token typed as text — alone, and written out with its vision tags as a file about this
    // format holds it — is a plain token each time (llama.cpp's mtmd does the same); only the image
    // part's pad becomes cells. G2's second session ended on a refusal of such a tool result.
    let typed = "<|image_pad|> and <|vision_start|><|image_pad|><|vision_end|>";
    let mixed = json!([
        {"role": "user", "content": [{"type": "text", "text": typed}, image_part(&b), {"type": "text", "text": typed}]},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
            "function": {"name": "read_file", "arguments": "{\"file_path\":\"<|image_pad|>.rs\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": typed}]},
    ]);
    let (s, v) = chat(&r, json!({"messages": mixed})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["timings"]["image_n"], 1);
    assert_eq!(v["usage"]["prompt_tokens_details"]["image_tokens"], 12);
    let (prompt, cells) = {
        let sc = r.script.lock().unwrap();
        (
            sc.prompts.last().unwrap().clone(),
            sc.images.last().unwrap().clone(),
        )
    };
    assert_eq!(cells.len(), 1);
    let (at, n) = (cells[0].0, cells[0].1.tokens() as usize);
    assert_eq!(n, 12);
    assert_eq!(prompt.iter().filter(|&&t| t == pad).count(), 12 + 7);
    // two typed pads before the image, five after it, none of them next to another
    assert_eq!(prompt[..at].iter().filter(|&&t| t == pad).count(), 2);
    assert!(prompt[at + n..].windows(2).all(|w| w != [pad, pad]));
    let (_, shown) = call(
        &r,
        "POST",
        "/apply-template",
        Some(json!({"messages": mixed})),
    )
    .await;
    let shown = serde_json::from_str::<Value>(&shown).unwrap()["prompt"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(shown.matches("<|image_pad|>").count(), 8);
    assert!(!shown.contains("text_image_pad"));
    assert_eq!(r.app.tok.encode(&shown, true).len() + 11, prompt.len());
    // refused: URLs to fetch, broken data, an unsupported part
    let bad = async |content: Value| {
        let (s, v) = chat(
            &r,
            json!({"messages": [{"role": "user", "content": content}]}),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
        v["error"]["message"].as_str().unwrap().to_string()
    };
    assert!(
        bad(json!([image_part("https://example.com/a.png")]))
            .await
            .contains("not fetched")
    );
    assert!(
        bad(json!([image_part("data:image/png;base64,AAAA")]))
            .await
            .contains("image")
    );
    assert!(
        bad(json!([{"type": "unknown_part"}]))
            .await
            .contains("unknown_part")
    );
    // min = max = 1024 (the route's setting): an upscaled image passes 1024 and is taken up to the cap
    let Some(route) = rig_vision(8192, "x", (1024, 1024)) else {
        return;
    };
    let one = |uri: String| json!({"messages": [{"role": "user", "content": [image_part(&uri)]}]});
    let (s, v) = chat(&route, one(png_uri(1000, 620, 4))).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let g = route.script.lock().unwrap().images[0][0].1;
    assert_eq!((g.nx, g.ny), (41, 26));
    let (s, v) = chat(&route, one(png_uri(2000, 20, 5))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("embeddings")
    );
    // an image that does not fit the context
    let Some(small) = rig_vision(64, "x", (8, 4096)) else {
        return;
    };
    let (s, v) = chat(
        &small,
        json!({"messages": [{"role": "user", "content": [image_part(&png_uri(640, 640, 3))]}]}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(v["error"]["type"], "exceed_context_size_error");
}

/// A request that is rejected (too long for the context) must leave the tokenizer's span cache to
/// the conversation before it: that conversation's next request still finds its spans.
#[tokio::test]
async fn rejected_request_keeps_the_span_cache() {
    let Some(r) = rig(8192, "x") else {
        return eprintln!("model absent, skipped");
    };
    let Some(before) = r.app.prompt_span_counts() else {
        return eprintln!("no span cache for this tokenizer, skipped");
    };
    assert_eq!(before, (0, 0));
    let turn = |i: usize| format!("Turn {i}: {}", "the quick brown fox jumps. ".repeat(20));
    let convo: Vec<Value> = (0..12)
        .map(|i| json!({"role": if i % 2 == 0 { "user" } else { "assistant" }, "content": turn(i)}))
        .chain([json!({"role": "user", "content": "go on"})])
        .collect();
    let (s, v) = chat(&r, json!({"messages": convo})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let (h1, m1) = r.app.prompt_span_counts().unwrap();
    assert!(h1 == 0 && m1 >= 12, "cold: {h1} hits, {m1} misses");
    // another conversation, too long for the context: rejected before it reaches the engine
    let big: Vec<Value> = (100..240)
        .map(|i| json!({"role": if i % 2 == 0 { "user" } else { "assistant" }, "content": turn(i)}))
        .chain([json!({"role": "user", "content": "go on"})])
        .collect();
    let (s, v) = chat(&r, json!({"messages": big})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(v["error"]["type"], "exceed_context_size_error");
    let (h2, m2) = r.app.prompt_span_counts().unwrap();
    // the first conversation again: every span from the cache
    let (s, v) = chat(&r, json!({"messages": convo})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let (h3, m3) = r.app.prompt_span_counts().unwrap();
    assert_eq!(m3, m2, "spans tokenized again after the rejected request");
    assert!(h3 - h2 >= 12);
    // and an accepted request does replace it
    let other: Vec<Value> = (200..212)
        .map(|i| json!({"role": if i % 2 == 0 { "user" } else { "assistant" }, "content": turn(i)}))
        .chain([json!({"role": "user", "content": "go on"})])
        .collect();
    let (s, _) = chat(&r, json!({"messages": other})).await;
    assert_eq!(s, StatusCode::OK);
    let (_, m4) = r.app.prompt_span_counts().unwrap();
    let (s, _) = chat(&r, json!({"messages": convo})).await;
    assert_eq!(s, StatusCode::OK);
    let (_, m5) = r.app.prompt_span_counts().unwrap();
    assert!(m5 - m4 >= 12, "the cache follows the last accepted request");
    assert_eq!(r.script.lock().unwrap().prompts.len(), 4);
}

/// A streaming request still owns capacity after the HTTP headers have gone out.
/// Holding the jobs without a worker makes queue saturation deterministic.
#[tokio::test]
async fn admission_survives_stream_headers_and_disconnect() {
    let (tx, rx) = std::sync::mpsc::channel::<Command>();
    let mut app = App::new(fixture::model(), 4096, tx, Arc::new(AtomicBool::new(false))).unwrap();
    app.stream_wait = Duration::ZERO;
    let service = router(Arc::new(app));
    let post = |path: &str| {
        service.clone().oneshot(
            Request::post(path)
                .body(Body::from(
                    json!({"messages":user("hi"), "max_tokens": 1, "stream":true}).to_string(),
                ))
                .unwrap(),
        )
    };
    for _ in 0..8 {
        let response = post("/v1/chat/completions").await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        drop(response);
    }
    for path in ["/v1/messages", "/chat/completions", "/tokenize"] {
        let r = post(path).await.unwrap();
        assert_eq!(r.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(r.headers()["retry-after"], "1");
        if path == "/v1/messages" {
            let b = r.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(
                serde_json::from_slice::<Value>(&b).unwrap()["type"],
                "error"
            );
        }
    }
    let health = service
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::OK);
    let body = health.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(
        serde_json::from_slice::<Value>(&body).unwrap()["pending"],
        8
    );
    let first = rx.try_recv().unwrap();
    let Command::Gen(first) = first else {
        panic!("expected a generation job");
    };
    assert!(first.cancel.load(Ordering::Relaxed));
    first.sink.finish(Ok(GenStats::default()));
    assert_eq!(post("/v1/messages").await.unwrap().status(), StatusCode::OK);
}

/// A worker can disappear with a job in hand and several more in its receiver.
/// Both a disconnected client and a client still reading SSE must stop counting as pending.
#[tokio::test]
async fn worker_loss_drains_pending_requests() {
    let (tx, rx) = std::sync::mpsc::channel::<Command>();
    let mut app = App::new(fixture::model(), 4096, tx, Arc::new(AtomicBool::new(false))).unwrap();
    app.stream_wait = Duration::ZERO;
    let app = Arc::new(app);
    let service = router(app.clone());
    let post = || {
        service.clone().oneshot(
            Request::post("/v1/chat/completions")
                .body(Body::from(
                    json!({"messages":user("hi"), "stream":true}).to_string(),
                ))
                .unwrap(),
        )
    };
    let reading = post().await.unwrap();
    assert_eq!(reading.status(), StatusCode::OK);
    let active = rx.try_recv().unwrap();
    let Command::Gen(active) = active else {
        panic!("expected a generation job");
    };
    for _ in 1..8 {
        assert_eq!(post().await.unwrap().status(), StatusCode::OK);
    }
    assert_eq!(app.metrics.pending.load(Ordering::Relaxed), 8);
    drop(rx);
    drop(active);
    let body = reading.into_body().collect().await.unwrap().to_bytes();
    assert!(
        std::str::from_utf8(&body)
            .unwrap()
            .contains("engine thread is gone")
    );
    assert_eq!(app.metrics.pending.load(Ordering::Relaxed), 0);
    assert_eq!(app.metrics.failures.load(Ordering::Relaxed), 8);

    // All permits are available again. A new job reaches the dead channel.
    let response = post().await.unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert!(
        std::str::from_utf8(&body)
            .unwrap()
            .contains("engine thread is gone")
    );
    assert_eq!(app.metrics.pending.load(Ordering::Relaxed), 0);
    assert_eq!(app.metrics.failures.load(Ordering::Relaxed), 9);
    let response = service
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

/// No model files or GPU required. Only admitted jobs reach the worker.
#[tokio::test]
async fn experimental_output_reserve_is_checked_before_dispatch() {
    for ctx in [393216, 524288, 786432, 1048576] {
        let r = scripted(
            fixture::model(),
            ctx,
            "ok",
            Duration::from_secs(3),
            None,
            false,
        );
        let mut body = json!({"messages":user("boundary")});
        let (status, initial) = chat(&r, body.clone()).await;
        assert_eq!(status, StatusCode::OK);
        let room = ctx - initial["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
        for key in ["max_completion_tokens", "max_tokens", "n_predict"] {
            for n in [room + 1, usize::MAX, room, room - 1] {
                body[key] = json!(n);
                let (status, result) = chat(&r, body.clone()).await;
                if n > room {
                    assert_eq!(status, StatusCode::BAD_REQUEST);
                    assert_eq!(result["error"]["type"], "exceed_context_size_error");
                } else {
                    assert_eq!(status, StatusCode::OK);
                }
            }
            body.as_object_mut().unwrap().remove(key);
        }
        assert_eq!(
            r.script.lock().unwrap().max_tokens,
            [room, room, room - 1, room, room - 1, room, room - 1]
        );
    }
}

#[tokio::test]
async fn rendered_boundaries_include_the_last_input_and_one_output() {
    // Use the byte tokenizer so these checks run without a model installation.
    let ctx = 524288;
    let r = scripted(
        fixture::model(),
        ctx,
        "ok",
        Duration::from_secs(3),
        None,
        false,
    );
    let req = |n, max| json!({"messages":user(&"a".repeat(n)), "max_tokens":max});
    let (_, first) = chat(&r, req(1, 1)).await;
    let overhead = first["usage"]["prompt_tokens"].as_u64().unwrap() as usize - 1;
    let mut dispatched = 1;
    for boundary in [90112, 262144, ctx] {
        for n in boundary - 1..=boundary + 1 {
            let (status, reply) = chat(&r, req(n - overhead, 1)).await;
            if n < ctx {
                assert_eq!(status, StatusCode::OK);
                assert_eq!(reply["usage"]["prompt_tokens"], n);
                dispatched += 1;
            } else {
                assert_eq!(status, StatusCode::BAD_REQUEST);
                assert_eq!(reply["error"]["type"], "exceed_context_size_error");
            }
        }
    }
    assert_eq!(chat(&r, req(1, 1)).await.0, StatusCode::OK);
    assert_eq!(r.script.lock().unwrap().prompts.len(), dispatched + 1);
}

/// Filling one conversation must never spend another one's context allowance.
#[tokio::test]
async fn last_context_position_and_independent_child() {
    for ctx in [
        16384, 32768, 65536, 98304, 131072, 262144, 393216, 524288, 786432, 1048576,
    ] {
        let Some(r) = rig(ctx, "One two three.") else {
            return;
        };
        let request = |n| json!({"messages":user(&" child".repeat(n)), "max_tokens":4096});
        let (s, short) = chat(&r, request(1)).await;
        assert_eq!(s, StatusCode::OK);
        let overhead = short["usage"]["prompt_tokens"].as_u64().unwrap() as usize - 1;
        let mut final_position = request(ctx - overhead - 1);
        if ctx > 262144 {
            final_position["max_tokens"] = json!(1);
        }
        let (s, last) = chat(&r, final_position).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(last["usage"]["prompt_tokens"], ctx - 1);
        assert_eq!(last["choices"][0]["finish_reason"], "length");
        let (s, full) = chat(&r, request(ctx - overhead)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        assert_eq!(full["error"]["type"], "exceed_context_size_error");
        let (s, over) = chat(&r, request(ctx - overhead + 1)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        assert_eq!(over["error"]["type"], "exceed_context_size_error");
        let (s, child) = chat(&r, request(2)).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(child["usage"]["prompt_tokens"], overhead + 2);
        assert_eq!(r.script.lock().unwrap().max_tokens, [4096, 1, 4096]);
    }
}

/// A fenced example followed by a real call, with literal tags in all three parts.
/// Check reconstructed SSE arguments too. A spurious closing tag used to truncate them.
#[tokio::test]
async fn literal_tags_in_generated_tokens() {
    let Some(r) = rig(4096, "") else {
        return eprintln!("model absent, skipped");
    };
    let tools = json!([{"type":"function","function":{"name":"lookup","parameters":{
        "type":"object","properties":{"key":{"type":"string"}}}}}]);
    let reason = "Quoted </think> here. Still thinking.";
    let example = "```xml\n<tool_call>\n<function=lookup>\n<parameter=key>\nblue\n</parameter>\n</function>\n</tool_call>\n```";
    let key = "rød </tool_call> 東京";
    let tok = &r.app.tok;
    let mut ids = tok.encode(reason, false);
    ids.extend(tok.encode("</think>", true));
    ids.extend(tok.encode(example, false));
    let literal_only = ids.clone();
    ids.extend(tok.encode("<tool_call>\n<function=lookup>\n<parameter=key>\n", true));
    ids.extend(tok.encode(key, false));
    ids.extend(tok.encode("\n</parameter>\n</function>\n</tool_call>", true));
    let body = json!({"messages":user("hi"), "tools":tools, "max_tokens":512});
    for round in [1, 2, 3, 4, ids.len() + 1] {
        {
            let mut s = r.script.lock().unwrap();
            s.round = round;
            s.reply_ids = Some(ids.clone());
        }
        let (status, v) = chat(&r, body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let choice = &v["choices"][0];
        let msg = &choice["message"];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(msg["reasoning_content"], reason);
        assert_eq!(msg["content"], example);
        let calls = msg["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "lookup");
        let args = calls[0]["function"]["arguments"].as_str().unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(args).unwrap(),
            json!({"key":key})
        );

        let mut stream = body.clone();
        stream["stream"] = json!(true);
        let (status, b) = call(&r, "POST", "/v1/chat/completions", Some(stream)).await;
        assert_eq!(status, StatusCode::OK, "{b}");
        let (mut text, mut thought, mut name, mut args) =
            (String::new(), String::new(), String::new(), String::new());
        let mut ended = false;
        for data in events(&b).into_iter().filter(|s| *s != "[DONE]") {
            let ev: Value = serde_json::from_str(&data).unwrap();
            let c = &ev["choices"][0];
            let d = &c["delta"];
            thought += d["reasoning_content"].as_str().unwrap_or_default();
            text += d["content"].as_str().unwrap_or_default();
            if let Some(parts) = d["tool_calls"].as_array() {
                for part in parts {
                    assert_eq!(part["index"], 0);
                    name += part["function"]["name"].as_str().unwrap_or_default();
                    args += part["function"]["arguments"].as_str().unwrap_or_default();
                }
            }
            ended |= c["finish_reason"] == "tool_calls";
        }
        assert!(ended);
        assert_eq!(thought, reason);
        assert_eq!(text, example);
        assert_eq!(name, "lookup");
        assert_eq!(
            serde_json::from_str::<Value>(&args).unwrap(),
            json!({"key":key})
        );
    }

    r.script.lock().unwrap().reply_ids = Some(literal_only);
    let (_, v) = chat(&r, body.clone()).await;
    let c = &v["choices"][0];
    assert_eq!(c["finish_reason"], "stop");
    assert_eq!(c["message"]["content"], example);
    assert!(c["message"].get("tool_calls").is_none());
    // Text stops still take precedence, even across a genuine tag ID.
    for special in [false, true] {
        let mut ids = tok.encode("go</think>okEND", true);
        ids.extend(tok.encode("<tool_call>ignored", special));
        let mut req = body.clone();
        req["stop"] = json!("END<tool_call>");
        {
            let mut s = r.script.lock().unwrap();
            s.reply_ids = Some(ids);
            s.round = 1;
        }
        let (_, v) = chat(&r, req).await;
        assert_eq!(v["choices"][0]["message"]["content"], "ok");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
    }
}

#[path = "lq2/capture.rs"]
mod lq2;
#[path = "lq2/native.rs"]
mod native;
#[tokio::test]
async fn chat_without_weights() {
    let r = transport("why</think>hello");
    let (status, v) = chat(
        &r,
        json!({"messages":user("hi"),"reasoning_effort":"medium"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["choices"][0]["message"]["content"], "hello");
    let (status, b) = call(
        &r,
        "POST",
        "/v1/chat/completions",
        Some(json!({"messages":user("hi"),"stream":true})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(events(&b).last().unwrap(), "[DONE]");
    for choice in [
        json!("required"),
        json!("typo"),
        json!({"function":{"name":"missing"}}),
    ] {
        assert_eq!(
            chat(&r, json!({"messages":user("hi"),"tool_choice":choice}))
                .await
                .0,
            StatusCode::BAD_REQUEST
        );
    }
}

#[tokio::test]
async fn timed_out_unload_cancels_the_queued_command() {
    let (tx, rx) = std::sync::mpsc::channel();
    let mut app = App::new(fixture::model(), 4096, tx, Arc::new(AtomicBool::new(true))).unwrap();
    app.unload_timeout = Some(Duration::from_millis(5));
    let service = router(Arc::new(app));
    let post = || {
        service
            .clone()
            .oneshot(Request::post("/unload").body(Body::empty()).unwrap())
    };
    assert_eq!(post().await.unwrap().status(), StatusCode::GATEWAY_TIMEOUT);
    let queued = rx.try_recv().unwrap();
    let Command::Unload { done, .. } = &queued else {
        panic!()
    };
    assert!(done.is_closed());
    assert_eq!(
        post().await.unwrap().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    drop(queued);
    assert_eq!(post().await.unwrap().status(), StatusCode::GATEWAY_TIMEOUT);
}

#[tokio::test]
async fn sleep_blocks_both_adapters_until_explicit_resume() {
    let r = transport("ok");
    assert_eq!(call(&r, "POST", "/sleep", None).await.0, StatusCode::OK);
    let req = json!({"model":"amd-engine","max_tokens":20,"messages":user("hi")});
    for path in ["/v1/chat/completions", "/v1/messages", "/chat/completions"] {
        let (code, body) = call(&r, "POST", path, Some(req.clone())).await;
        assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert!(body.contains("engine_asleep") && body.contains("/resume"));
    }
    assert!(r.script.lock().unwrap().prompts.is_empty());
    assert_eq!(call(&r, "POST", "/resume", None).await.0, StatusCode::OK);
    assert_eq!(chat(&r, req).await.0, StatusCode::OK);
}

#[tokio::test]
async fn sleep_timeout_keeps_the_release_barrier_and_admission_closed() {
    let (tx, rx) = std::sync::mpsc::channel();
    let mut app = App::new(fixture::model(), 4096, tx, Arc::new(AtomicBool::new(true))).unwrap();
    app.unload_timeout = Some(Duration::from_millis(5));
    let service = router(Arc::new(app));
    let post = |path: &str| {
        service
            .clone()
            .oneshot(Request::post(path).body(Body::empty()).unwrap())
    };
    assert_eq!(
        post("/sleep").await.unwrap().status(),
        StatusCode::GATEWAY_TIMEOUT
    );
    let queued = rx.try_recv().unwrap();
    let Command::Unload { done, .. } = &queued else {
        panic!()
    };
    assert!(!done.is_closed());
    assert_eq!(
        post("/resume").await.unwrap().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(
        post("/v1/chat/completions").await.unwrap().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    drop(queued);
    assert_eq!(post("/resume").await.unwrap().status(), StatusCode::OK);
}

#[tokio::test]
async fn side_checkpoint_miss_has_a_distinct_error_before_or_during_streaming() {
    for wait in [Duration::ZERO, Duration::from_secs(3)] {
        let r = scripted(fixture::model(), 4096, "", wait, None, true);
        r.script.lock().unwrap().fail = Some(Failure::SideCheckpoint("no checkpoint".into()));
        let body = json!({"messages":user("hi"),"stream":true,
            "h20_side":2048,"thinking_budget_tokens":-1,"max_tokens":512,
            "metadata":{"session_id":"one","branch_id":"main"}});
        let (status, body) = call(&r, "POST", "/v1/chat/completions", Some(body)).await;
        let error: Value = if status == StatusCode::OK {
            serde_json::from_str(events(&body).last().unwrap()).unwrap()
        } else {
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
            serde_json::from_str(&body).unwrap()
        };
        assert_eq!(error["error"]["code"], 503);
        assert_eq!(error["error"]["type"], "side_checkpoint_unavailable");
    }
}

#[tokio::test]
async fn private_side_streams_short_content_without_merging_the_head() {
    let answer = "1234567890abcdefghij";
    let r = scripted(
        fixture::model(),
        4096,
        answer,
        Duration::from_secs(3),
        None,
        true,
    );
    for side in [false, true] {
        let mut body = json!({"messages":user("hi"),"reasoning_effort":"off","stream":true,
            "metadata":{"session_id":"one","branch_id":"main"}});
        if side {
            body["h20_side"] = json!(2048);
        }
        let (s, b) = call(&r, "POST", "/v1/chat/completions", Some(body)).await;
        assert_eq!(s, StatusCode::OK, "{b}");
        let parts: Vec<String> = events(&b)
            .into_iter()
            .filter(|x| *x != "[DONE]")
            .filter_map(|x| {
                let item: Value = serde_json::from_str(&x).unwrap();
                item["choices"][0]["delta"]["content"]
                    .as_str()
                    .map(str::to_owned)
            })
            .collect();
        assert_eq!(parts.concat(), answer);
        assert_eq!(parts.len() > 1, side);
    }
}
