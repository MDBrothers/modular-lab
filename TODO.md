# Roadmap & TODOs

Tracked next steps for `modular-lab` — covering both daily-driver OpenCode usability and Modular MAX architecture polish.

---

## 1. OpenCode / OpenAI Protocol Parity (`src/modular_lab/models/qwen4/server.py`)
- [ ] **Tool calling (`tools` / `tool_choice` → `tool_calls`):**
  - Inject Qwen4 ChatML tool definitions into `format_chat(...)`.
  - Parse `<tool_call>...</tool_call>` blocks into structured OpenAI `tool_calls` for both non-streaming and SSE streaming responses.
- [ ] **`reasoning_content` streaming split:**
  - Parse `<think>...</think>` into `delta.reasoning_content` / `message.reasoning_content` separately from `content`.
- [ ] **Full sampling & request controls:**
  - Support `seed`, `min_p`, `top_k`, `repeat_penalty`, `presence_penalty`, and `max_completion_tokens`.

## 2. Startup Time & Deployment Ergonomics
- [ ] **Cut cold JIT compile time (`~129s` → `< 25s`):**
  - Investigate compiled MAX graph serialization/caching on disk across process restarts.
  - Evaluate fusing the full 40-layer trunk into 1–2 MAX `Graph`s (reduces both compile overhead and per-token Python `.execute()` dispatch).
- [ ] **Safe Vulkan/ROCm backend switcher (Strix Halo):**
  - Add a helper/systemd template that cleanly unloads Vulkan (`llama-router`) before starting ROCm/MAX (`qwen4-serve`) so the two drivers never overlap on unified memory.

## 3. Prefill & Ultra-Long-Context Performance
- [ ] **Mid-tier `M = 128` / `M = 256` WMMA prefill graph:**
  - Eliminate the throughput drop when non-512-aligned prompt tails fall back to `M = 16`.
- [ ] **WMMA sparse prefill attention (`custom_ops/qsa_sparse_attn.mojo`):**
  - Replace the decode-style 4-warp loop during `M = 512` prefill with a tiled `v_wmma` attention kernel to push `20K+` prefill closer to `900+ tok/s`.
- [ ] **`128K–256K` live Needle-in-a-Haystack benchmark:**
  - Extend `benchmarks/bench_qwen4_long_context.py` with an optional `--tokens 131072` mode to verify sustained QSA Top-512 retrieval and decode throughput at full repository scale.

## 4. Modular MAX Ecosystem & Broader Model Support
- [ ] **`max.pipelines` / `max serve` integration:**
  - Register `qwen4` as a native `max.pipelines` architecture backed by `custom_ops/` to leverage Modular's production OpenAI server, continuous batching, and metrics.
- [ ] **Multimodal vision (`mmproj`):**
  - Wire Qwen4's ViT vision encoder + projector for image/screenshot inputs.
- [ ] **Generalize `custom_ops/` for additional GGUF architectures:**
  - Parameterize compile-time MoE/attention constants (`E`, `TOP_K`, `ATTN_D`) so the same Mojo GGUF kernels drop directly into other models (e.g., Qwen3-MoE, Gemma4, DeepSeek, Llama).
