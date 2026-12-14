# Roadmap & TODOs

Tracked next steps for `modular-lab` — covering both daily-driver OpenCode usability and Modular MAX architecture polish.

---

## 1. OpenCode / OpenAI Protocol & Multimodal Parity (`src/modular_lab/models/qwen4/server.py`, `vision.py`)
- [x] **Tool calling (`tools` / `tool_choice` → `tool_calls`):**
  - Inject Qwen4 ChatML tool definitions into `format_chat(...)` (`gguf_tokenizer.py`) with exact tool-result ID ordering.
  - Parse `<tool_call>...</tool_call>` XML and JSON fallback into structured OpenAI `tool_calls` for both non-streaming and SSE streaming responses.
- [x] **`reasoning_content` streaming split & `reasoning_effort`:**
  - Parse `<think>...</think>` into `delta.reasoning_content` / `message.reasoning_content` separately from `content`, supporting `off`/`low`/`medium`/`high`/`xhigh` and `enable_thinking`.
- [x] **Full sampling & request controls:**
  - Support `seed`, `min_p`, `top_k`, `repeat_penalty`, `presence_penalty`, `max_completion_tokens`, `stop`, and `stream_options.include_usage`.
- [x] **Multimodal vision (`mmproj-BF16.gguf` + IMRoPE):**
  - 27-layer `Qwen4VisionEncoder` (`vision.py`) + `qwen4_qsa_sparse_attn_mrope` (`custom_ops/qsa_sparse_attn.mojo`) + `pos_delta` offset propagation for text decoding after images.

## 2. Startup Time, Multi-Slot Serving & Deployment Ergonomics
- [x] **MEF disk caching (`~138s` → `~54–67s` warm reload):**
  - Graph-prefix SHA-256 fingerprinting (`_compute_mef_fingerprint`) + atomic `export_mefs` / `precompiled_mefs` reload (`--mef-cache-dir`).
- [x] **4-slot dynamic KV pool, cooperative GPU lock & `.npz` snapshots:**
  - Lazy per-slot `SlotState` (`--num-slots 4`) with prefix-affinity + LRU scheduling, per-chunk/cycle `gpu_lock` yielding, `GET /slots`, and `POST /v1/cache/{save,load}`.
- [x] **Worker-supervisor lifecycle & systemd cutover unit (`deploy/qwen4-max.service`):**
  - Lightweight CPU HTTP supervisor (`SupervisorServer`) with `GET /models`, `POST /models/unload?wait=1` (frees `~108 GB` `MemAvailable` on Strix Halo), `POST /models/load`, and automatic warm-MEF reload on incoming requests.
- [ ] **Evaluate fusing the full 40-layer trunk into 1–2 MAX `Graph`s:**
  - Reduces both MEF reload time and per-token Python `.execute()` dispatch overhead.

## 3. Prefill & Ultra-Long-Context Performance
- [x] **Mid-tier `M = 128` WMMA prefill graph:**
  - Eliminated the `M = 16` fallback cliff for 128–511 token prompt/tool tails in `decoder.py` (`512 -> 128 -> 16 -> 1`), plus added idle oversized KV slot shrinking (`900s` -> `initial_kv_cap`), `POST /slots/reset`, case-insensitive boolean tool coercion, and `ThinkLoopDetector` in `server.py`.
- [ ] **WMMA sparse prefill attention (`custom_ops/qsa_sparse_attn.mojo`):**
  - Replace the decode-style 4-warp loop during `M = 512` prefill with a tiled `v_wmma` attention kernel to push `20K+` prefill closer to `900+ tok/s`.
- [ ] **`128K–256K` live Needle-in-a-Haystack benchmark:**
  - Extend `benchmarks/bench_qwen4_long_context.py` with an optional `--tokens 131072` mode to verify sustained QSA Top-512 retrieval and decode throughput at full repository scale.

## 4. Modular MAX Ecosystem & Broader Model Support
- [ ] **`max.pipelines` / `max serve` integration:**
  - Register `qwen4` as a native `max.pipelines` architecture backed by `custom_ops/` to leverage Modular's production OpenAI server, continuous batching, and metrics.
- [ ] **Generalize `custom_ops/` for additional GGUF architectures:**
  - Parameterize compile-time MoE/attention constants (`E`, `TOP_K`, `ATTN_D`) so the same Mojo GGUF kernels drop directly into other models (e.g., Qwen3-MoE, Gemma4, DeepSeek, Llama).
