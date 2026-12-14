# modular-lab

Portable **Mojo 1.4** custom GPU kernels and end-to-end LLM inference implementations for **Modular MAX 27.1+**, verified across **AMD RDNA 3.5 (`gfx1151`, Ryzen AI Max+ 395 / Radeon 8060S)** and **NVIDIA Ada (`sm_89`, RTX 4080 SUPER)**.

The centerpiece is a zero-copy GGUF quantized kernel library (`custom_ops/`) paired with a full 40-layer + Layer-40 MTP **Qwen4-35B-A3B** engine supporting **512K–1M token contexts** via on-the-fly Float64-phase RoPE, dynamic paged group-32 `q8_0` KV caching, native QSA sparse attention, and multi-turn prompt prefix caching.

---

## Repository Layout

```text
modular-lab/
├── custom_ops/                     # Portable Mojo 1.4 GPU custom ops (gfx1151 & sm_89)
│   ├── linear_fixed_point.mojo     # W8A16 / W4A16 decode GEMV & 64x64 tiled dequant
│   ├── gguf_moe.mojo               # Zero-copy Q5_K, Q6_K, IQ4_XS, Q4_K linear & MoE
│   ├── prefill_wmma.mojo           # Paired-nibble Q5_K/Q6_K dequant & sorted MoE
│   ├── wmma_quant_gemm.mojo        # Fused dequant-in-WMMA (INT8, Q5_K) & WMMA-16 MoE
│   ├── gdn_wy_wmma.mojo            # Chunkwise parallel WY-form GatedDeltaNet (v_wmma)
│   ├── qsa_sparse_attn.mojo        # Float64 RoPE + group-32 q8_0 KV + QSA Top-512 indexer
│   ├── qwen4_ops.mojo              # Fused HC-4, GDN decode/MTP verify, FlashDecoding GQA
│   ├── moe_fixed_point.mojo        # Fixed-point W8A16/W4A16 grouped MoE
│   ├── fused_swiglu.mojo           # Fused SwiGLU activation
│   └── README.md                   # Detailed kernel catalog & ISA notes
├── src/modular_lab/
│   ├── layers/                     # Shared MAX Graph wrappers (fixed_point, hyper_connection)
│   ├── quant_utils.py              # Group-32 INT8/INT4/BF16 packing helpers
│   └── models/qwen4/               # Full Qwen4-35B-A3B MAX + Mojo engine & OpenAI server
│       ├── decoder.py              # 40L + Layer-40 MTP decoder, 4-slot KV, snapshots, MEF cache
│       ├── gguf_loader.py          # Zero-copy GGUF shard reader + memmapped PLE lookup
│       ├── gguf_tokenizer.py       # Rust BPE tokenizer + Qwen4 ChatML/tools formatter
│       ├── vision.py               # 27-layer BF16 ViT + merger encoder (mmproj-BF16.gguf)
│       └── server.py               # OpenAI/OpenCode HTTP/SSE server + worker supervisor
├── deploy/
│   └── qwen4-max.service           # Production systemd unit for Strix Halo (`10.42.0.2:8080`)
├── tests/
│   ├── test_gguf_ops.py            # Cross-GPU Mojo kernel tests (no GGUF files required)
│   ├── test_server_protocol.py     # ChatML, tool_call parser, effort, sampling & MEF hash tests
│   ├── test_vision_vit.py          # ViT preprocessing & MAX GPU block/merger tests
│   ├── test_multimodal_prompt.py   # IMRoPE 3D positions & qwen4_qsa_sparse_attn_mrope GPU test
│   └── test_slots.py               # 4-slot prefix/LRU, snapshot path guard & supervisor tests
└── benchmarks/
    └── bench_qwen4_long_context.py # 20K needle-in-a-haystack, prefix cache & 512K/1M proof
```

---

## Verified Performance (`Qwen4-35B-A3B` GGUF on AMD Strix Halo `gfx1151`)

Hardware: AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 128 GiB LPDDR5X-8000 unified memory, 256 GB/s).

| Metric | `modular-lab` (MAX 27.1 + Mojo 1.4) | `llama.cpp` Vulkan Baseline |
| :--- | :---: | :---: |
| **Short decode (`MTP k=2`, `5 → 64`)** | **`87.26 tok/s`** (`64/64` exact vs `M=1`, `84.8%` acc) | `82.78 tok/s` |
| **Single-token decode (`M=1`)** | **`52.1–57.4 tok/s`** | `54.39 tok/s` |
| **Batched prefill (`512` chunk / `19,870` tok)** | **`982.4 tok/s`** (512) · **`725.4 tok/s`** (`~20K` w/ MTP KV) | `973.7 tok/s` (short) |
| **Sustained decode @ `~20K` ctx (`19,923 → 64`)** | **`67.00 tok/s`** (`2/2` buried needles retrieved exact) | — |
| **Multi-turn prefix cache TTFT (`~20K` ctx)** | **`250.8 ms`** (live) · **`493.7 ms`** (ChatML `<think>` cp) vs `27.4 s` cold (**55×–109×**) | — |
| **VRAM @ `4K` / `64K` / `512K` / `1M` `q8_0` cap** | **`20.35 GB`** / **`21.11 GB`** / **`26.80 GB`** / **`33.30 GB`** | `~43 GB` (`512K q8_0`) |

All hot kernels compile with **0 register scratch spills** on `gfx1151` (e.g., `kv_rope_store_i8`: 17 VGPRs, `idx_topk512`: 22 VGPRs, `idx_score_blocks`: 35 VGPRs, `gqa_sparse_i8`: 95 VGPRs).

---

## Quickstart

### 1. Install dependencies
Requires [uv](https://docs.astral.sh/uv/) and a MAX-supported AMD (`ROCm`) or NVIDIA (`CUDA`) GPU:

```bash
uv sync
```

### 2. Run the cross-GPU Mojo kernel unit tests (no model download required)
Generates synthetic quantized tensors (`Q8_0`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q4_K`, WY-GDN, group-32 `q8_0` KV, QSA Top-512 needle selection) and verifies numerical exactness against reference implementations:

```bash
uv run python tests/test_gguf_ops.py
```

To precompile just the Mojo custom op package:

```bash
uv run mojo precompile custom_ops -o /tmp/custom_ops.mojoc
```

### 3. Serve `Qwen4-35B-A3B` from existing GGUF shards (with Vision, 4 Slots, MEF Cache & Lifecycle)
```bash
uv run qwen4-serve \
  --shards /path/to/Qwen4-35B-A3B-00001-of-00002.gguf /path/to/Qwen4-35B-A3B-00002-of-00002.gguf \
  --mmproj /path/to/mmproj-BF16.gguf \
  --num-slots 4 --host 127.0.0.1 --port 8090 --max-seq 524288
```

See [deploy/qwen4-max.service](deploy/qwen4-max.service) for the production systemd unit (`10.42.0.2:8080`). For unit tests (including ViT, IMRoPE, protocol, and supervisor checks):

```bash
uv run python -m unittest -v tests/test_server_protocol.py tests/test_vision_vit.py tests/test_multimodal_prompt.py tests/test_slots.py
```

Or pass shards via environment variable:
```bash
export QWEN4_GGUF_SHARDS="/path/to/shard1.gguf:/path/to/shard2.gguf"
uv run python benchmarks/bench_qwen4_long_context.py
```

---

## Design Highlights

- **Zero-copy GGUF execution on GPU:** Reads `Q8_0`, `Q5_K`, `Q6_K`, `Q4_K`, and `IQ4_XS` weight blocks directly in Mojo kernels; keeps the 11 GB Per-Layer Embedding (PLE) table memory-mapped in host OS page cache so GPU VRAM stays at ~20.4 GB at startup.
- **Native RDNA 3.5 `v_wmma_f32_16x16x16_bf16` prefill:** Fused dequant-in-WMMA dense GEMMs, 16-token WMMA MoE tiles, and 32-token chunkwise parallel WY-form GatedDeltaNet (3.3× faster than sequential GDN prefill).
- **Zero-recompile dynamic `4K → 1M` paged KV:** Symbolic `"kv_cap"` / `"pool_cap"` MAX `BufferType` dimensions let one compiled graph grow on demand on GPU (`4K → 16K → 64K → 256K → 512K → 1M`) in `< 1 s` without restarting or recompiling.
- **Native Qwen4 QSA Sparse Token Indexer:** Pools every 4 raw indexer keys, scores completed blocks with 4-head ReLU dot products, and selects exact Top-512 blocks via a 2-pass 256-bin LDS `ds_add_u32` histogram across all 10 Full-Attention layers and Layer-40 MTP.
- **Full OpenCode & Multimodal Parity:** Exact ChatML tool calling (`tools` → `tool_calls`), `<think>` `reasoning_content` split (`off`/`low`/`medium`/`high`/`xhigh`), `mmproj-BF16.gguf` ViT vision + `[11, 11, 10, 0]` IMRoPE (`93.5 tok/s` multimodal prefill, `21.5 GB` active across 4 slots), `.npz` KV disk snapshots, MEF disk caching (`66–67s` warm reload), and worker-supervisor `/models/unload` (frees `~108 GB` `MemAvailable`) with automatic warm-MEF reload.

---

## Roadmap & TODOs

See [TODO.md](TODO.md) for completed milestones and remaining optimization work (full-trunk graph fusion, mid-size WMMA prefill tier, WMMA sparse prefill attention, and `max.pipelines` integration).

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
