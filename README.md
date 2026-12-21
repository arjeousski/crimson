# AMD-XTX-Qwen4-Engine — Qwen4-35B-A3B on Radeon RX 7900 XT (20 GiB)

> **RX 7900 XT derivative of [Maggus407/Crimson](https://github.com/Maggus407/Crimson)** (MIT) —
> dynamic MoE VRAM budgeting, a GPU expert cache for the spilled layers, shared KV/MoE pools,
> ring-ahead prefill streaming and prefill ring-keep fit the 24 GB-XTX engine on a 20 GiB card;
> the adaptations also draw on `Theblackcat98/rdna3-qwen4-opt` and `Avalon`. Clone:
> `git clone https://github.com/arjeousski/AMD-XTX-Qwen4-Engine.git`. **Everything after the
> horizontal rule is the upstream README, verbatim** — its XTX numbers and instructions included.

## Performance — RX 7900 XT (20 GiB)

RX 7900 XT · text only · serving config (`--ctx 262144 --kv q8 --spec 2 --park-budget 10` + the serving env) · medians over repeats · binary `3e152e71`, 2026-12-18 · [protocol](bench/PROTOCOL.md) · raw measurement records on the `dev-records` branch

| Workload | Cold prefill¹ | Cold decode¹ | Cold first token¹ | Warm resend² | Warm decode² | Misses cold→warm² |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| short (1,923) | 3,202 tok/s | 216.1 tok/s | 0.62 s | 45 ms | 216.0 tok/s | 156 → 21 |
| long40k (~42K) | 2,902 tok/s | 225.4 tok/s | 14.6 s | 47 ms | 229.6 tok/s | 278 → 40 |
| long80k (65,291) | 2,908 tok/s | 220.0 tok/s | 22.5 s | 48 ms | 219.9 tok/s | 277 → 31 |
| long128k (127,998) | 2,790 tok/s | 230.6 tok/s | 45.9 s | 49 ms | 220.8 tok/s | 246 → 22 |
| long250k (249,978) | 2,617 tok/s | 211.3 tok/s | 95.6 s | 25.7 s³ | 206.2 tok/s | 218 → 111 |

¹ Current stack at the serving config — full methodology, the older December-12 bench-endpoint table and the per-feature breakdowns: [7900xt.md](7900xt.md) → Benchmark detail.
² Warm = same-run resend; at ≤128K it hits the full prefix. Warm-resend first-token latency is box/session-state dependent — ~45–49 ms in this run; the 19–21 ms measured 2026-12-14 (same binary + serving config) has not reproduced since and is not a code or config change. ³ 250K warm resends are bimodal in this harness (interleaved eviction); back-to-back resends hit the full prefix at every depth.

Sparse decode — opt-in `engine/xtx-sparse` build + `SPARSE_ALLOW_XT=1`, adopted live — measures a small positive on this card (+1–4 % decode at short/mid depths, −1 % at 250K, text-identical); breakdown in [7900xt.md](7900xt.md).

## Recommended run settings

The numbers above come from this fork's serving configuration — the same one the engine box runs
(every knob explained in [7900xt.md](7900xt.md) → Knobs; the box adds `--mmproj`,
`--host-cache-budget 12` and a `--round-log` path on top):

```sh
cargo build --release --locked -p server --features engine/xtx-sparse

PF_MAX_TOK=2048 PF_F16=1 PF_ATTN_WMMA=1 MOE_SCRATCH_POOL=1 MOE_RING_KEEP=1 CKPT_EVERY=4096 \
  SPARSE_ALLOW_XT=1 AMD_ENGINE_DEVICE_KEEP_MIB=64 MOE_STATIC_PIN=1 MOE_DEVICE_CHECK=1 \
  MOE_PIN_EXT=2 MOE_DYNAMIC_PIN=1 MOE_PARK_HAND_MIN=131072 MOE_PARK_VICTIM_RETRY=1 \
  target/release/crimson-server --ctx 262144 --kv q8 --spec 2 --park-budget 10 --kv-hot 65536
```

`MOE_SEM_FINE` / `MOE_EXT_C` are default-ON and stay unset.

## Fork documentation

- [7900xt.md](7900xt.md) — XT technical detail: file-level changes, VRAM/host layout, the MoE how-it-works section, benchmark methodology and breakdowns, serving setup, every knob and env setting
- [docs/parked-storage.md](docs/parked-storage.md) — parked-session host storage as it works today: paged prefix-shared shelf, budgets, age-based eviction, refusal retry, plus the tried-and-rejected record
- [docs/layer-and-expert-selection.md](docs/layer-and-expert-selection.md) — expert pin and layer-selection research, and where we landed
- Measurement records (XT cards, bench results, dev todos): the `dev-records` branch · harnesses: `bench/bench_levels.py` (interleaved A/B), `bench/bench_7900xt.py`, window protocol in `bench/WINDOWS.md`

---

<!-- Everything below this line is the upstream README (Maggus407/Crimson, master),
     reproduced verbatim and unmodified — not this fork's numbers or instructions. -->

<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/crimson-dark.svg">
    <img src="docs/brand/crimson-light.svg" alt="Crimson" width="420">
  </picture>
</h1>

<p align="center">
  <strong>Run Qwen4-35B-A3B on a single Radeon. Work with your code from the terminal.</strong><br>
  Up to 1 million tokens of context on the RX 7900 XTX (experimental) · Linux · Rust · Vulkan<br>
  Experimental support for <a href="docs/setup.md#smaller-rdna3-cards">other RDNA3 cards</a>, including the RX 7900 XT and RX 7800 XT
</p>

<p align="center">
  <a href="#performance">Performance</a> · <a href="#harness">Harness</a> ·
  <a href="#download">Download</a> · <a href="#quick-start">Quick start</a> ·
  <a href="docs/server.md">API</a> · <a href="docs/benchmarks.md">Benchmarks</a>
</p>

Crimson is a local inference engine. Run it with the built-in terminal, connect your preferred
coding harness, or call the API directly.

## Performance

<details open>
<summary><strong>Qwen4-35B-A3B</strong> · UD-IQ4_XS · Radeon RX 7900 XTX (24 GB)</summary>

### Everyday use · 128K default and 256K

Crimson starts with a **128K window**. On these tasks the XTX generated **about 300 tokens/s**
with all expert weights in VRAM. Both setups below used high GPU clocks.
The optional 256K setup kept 61,440 positions of the attention cache on the GPU.

| Workload | Window | Input tokens | Output tokens | Prefill | First output | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reasoning | 128K | 407 | 512 | 3,700 tok/s | 118 ms | 301.4 tok/s |
| Copy | 128K | 1,307 | 512 | 5,211 tok/s | 259 ms | 285.3 tok/s |
| Code guide | 128K | 19,505 | 512 | 5,143 tok/s | 3.80 s | **323.5 tok/s** |
| Reasoning | 256K | 407 | 512 | 3,986 tok/s | 110 ms | 306.7 tok/s |
| Copy | 256K | 1,307 | 512 | 5,729 tok/s | 236 ms | 289.1 tok/s |
| Code guide | 256K | 19,505 | 512 | 6,463 tok/s | 3.03 s | **319.0 tok/s** |
| Source code | 256K | 249,978 | 512 | 5,354 tok/s | 46.70 s | 258.0 tok/s |

**Prefill** is how fast Crimson reads your prompt. **Decode** is how fast it writes
the answer. The window includes both. These results use 2,048-token chunks.
When less VRAM was available, the 128K server selected smaller chunks. Code guide
prefill fell to 4,628 tok/s while decode stayed at 322.5 tok/s.

### Experimental long context · 512K and 1M

Across five coding tasks, median decode reached **186.3 tokens/s** with
**500,000 input tokens** and **164.5 tokens/s** with **1,000,000 input tokens**.
These [optional windows](docs/xtx-context-checks.md) keep some expert weights
in system RAM. After reading the prompt, Crimson reuses the prefill buffer
to keep 472 frequently used experts in VRAM during longer answers.

| Workload | Window | Input tokens | Output tokens | Prefill | First text | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code review | 512K | 16,385 | 512 | 5,903 tok/s | 2.87 s | 230.5 tok/s |
| Prose | 512K | 16,385 | 512 | 5,940 tok/s | 2.82 s | 194.3 tok/s |
| Coding · median | 512K | 500,000 | 512 | 5,222 tok/s | 96.09 s | **186.3 tok/s** |
| Prose | 512K | 500,000 | 512 | 5,283 tok/s | 94.77 s | 166.3 tok/s |
| Retrieval | 512K | 500,000 | 41 | 5,179 tok/s | 96.83 s | 197.8 tok/s |
| Coding · median | 1M | 1,000,000 | 512 | 3,630 tok/s | 275.78 s | **164.5 tok/s** |
| Prose | 1M | 1,000,000 | 512 | 3,582 tok/s | 279.39 s | 149.8 tok/s |
| Retrieval | 1M | 1,000,000 | 41 | 3,607 tok/s | 277.78 s | 150.8 tok/s |

Each coding median covers five cold prompts. The other rows are single cold
requests. GPU clocks were automatic. The [paired tests](docs/benchmarks.md#long-context-expert-placement)
showed **29.3% faster decode at 500K** and **27.7% at 1M**. Reading the
prompt still accounts for most of the wait on a cold request.

**Retrieval remains experimental.** The model returned only 3 of 5 current
records at both depths. Two answers used outdated values.

</details>

[Benchmark settings](docs/benchmarks.md) ·
[Vision results](docs/benchmarks.md#vision) ·
[Other Radeon cards (experimental)](docs/setup.md#smaller-rdna3-cards)

## Harness

The built-in coding harness is **experimental and optional**. Run `crimson` in your project
folder to open the terminal and start or reuse the local engine.

**Prefer another harness?** Run `crimson server` to start the engine on its own. Connect
your client to `http://127.0.0.1:8090` using the [OpenAI or Anthropic API](docs/server.md).
The default model ID is `amd-engine`.

<p align="center">
  <a href="docs/harness/images/crimson-terminal-en.svg"><img src="docs/harness/images/crimson-terminal-en.svg" width="100%" alt="Completed conversation with a collapsed code block, an unverified result and the follow-up answer"></a>
</p>

- **Follow long answers.** Keep the task in view as code streams, queue a follow-up and keep typing your next draft.
- **Work with files.** Start in an empty folder to save new files automatically. Existing projects open read-only. Choose isolated edits to review a diff before applying changes.
- **Check the work.** Inspect tool calls and results with `Ctrl+O`. The terminal marks output as unverified when no check has run.
- **Resume a session.** Return to a saved conversation or branch it to try a different approach.

[Terminal shortcuts](docs/cli-tui.md) · [Coding guide and permissions](docs/harness/README.md)

## Download

1. Get the [Linux x86-64 release](https://github.com/Maggus407/Crimson/releases).
   Choose the **poll** archive, verify its checksum and extract it. Keep the binaries together.
2. Download both model files into `~/Downloads/` with their original names.
   [Part 1 · 20.5 GB][part1] · [Part 2 · 11.5 GB][part2] · [Checksums and setup](docs/setup.md#get-the-model)

<details>
<summary>Build from source</summary>

Install the [build requirements](docs/setup.md#requirements), then run

```sh
git clone https://github.com/Maggus407/Crimson.git
cd Crimson
cargo build --release --locked -p server -p cli
cd target/release
```

</details>

## Quick start

From the extracted release or build directory, run `./crimson` to try the terminal there.
To use the command in any project, keep the bundle in a permanent location and link the
launcher once. Skip this step if `crimson` is already on your `PATH`.

```sh
mkdir -p "$HOME/.local/bin"
ln -s "$PWD/crimson" "$HOME/.local/bin/crimson"
```

If your shell does not include that directory, add `export PATH="$HOME/.local/bin:$PATH"`
to your shell profile and open a new terminal.

> [!WARNING]
> Save your work and free about 21.7 GiB of VRAM before the first request. A GPU reset can close your desktop session.
> Keep the server on localhost. It has no authentication and shares caches across clients.

Open your project and start the coding terminal.

```sh
cd /path/to/project
crimson
```

Crimson uses the current directory and starts a local engine on `127.0.0.1:8090` if needed.
The first chat request loads the weights into VRAM. Exit with Ctrl+D on an empty input line.
A server started by this terminal stops when you exit.

For the API alone, run `crimson server`. Leave it running to share the engine across
terminals. Each `crimson` session will reuse it and leave it running on exit.
Use `crimson server --print-config` to check model discovery and settings.

Use `/permissions` to check whether the agent can edit files. To keep even an empty directory
read-only, start a standalone server and run `crimson agent chat --tui --mode read-only`.

Try asking *“Where does this project validate user input, and which tests cover it?”*

[Try the terminal without a model](docs/cli-tui.md#try-it-without-a-model) ·
[Setup and troubleshooting](docs/setup.md) · [What's new](CHANGELOG.md) ·
[Contributing](CONTRIBUTING.md) · [MIT license](LICENSE) · [Credits](THIRD-PARTY-NOTICES.md)

[part1]: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf?download=true
[part2]: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf?download=true
