# Reusable Mojo 1.4 GGUF & Fixed-Point GPU Kernels (`custom_ops`)

A portable, zero-external-dependency Mojo 1.4 custom-op library for **Modular MAX 27.1+**, verified on both **AMD RDNA 3.5 (`gfx1151`, Radeon 8060S / Strix Halo)** and **NVIDIA Ada (`sm_89`, RTX 4080 SUPER)**.

Designed for zero-copy GGUF inference directly on GPU with **0 register scratch spills** across all hot kernels and full RDNA 3.5 wave32 occupancy.

---

## Kernel Catalog

### 1. Fixed-Point Dense Linear & Vectorized WMMA Dequant ([linear_fixed_point.mojo](linear_fixed_point.mojo))
| Op Name | Weight Format | Best For | Key Optimizations |
| :--- | :--- | :--- | :--- |
| `linear_int8_w8a16` | `INT8` + `BF16` per-32 scales (lossless from GGUF `Q8_0`) | `M = 1` decode, `M = 3` MTP verify, `M = 4–32` | 512 B RDNA 3.5 DRAM/L2 channel-swizzle Split-K (`M=1`), 44-VGPR `width=8` `M=3` weight-reusing path, 2-row/warp `K<512` path |
| `linear_int4_w4a16` | Packed `UINT4` + `BF16` per-32 scales | `M = 1..16` | 4-token-tiled nibble unpack |
| `dequant_int8_bf16` | `INT8[N, K]` + `BF16[N, K/32]` → `BF16[K, N]` | `M >= 64` WMMA prefill | `64×64` tiled transpose (`64×65` bank-conflict-free LDS), 64 B coalesced loads, 128 B coalesced BF16 stores (`24` VGPRs, `0` spills; `0.45 ms` on `9216×2048`) |
| `dequant_int4_bf16` | `UINT8[N, K/2]` + `BF16[N, K/32]` → `BF16[K, N]` | `M >= 64` WMMA prefill | Tiled shared-memory transpose |

### 2. Native Zero-Copy GGUF Quantized Linear & MoE ([gguf_moe.mojo](gguf_moe.mojo))
| Op Name | GGUF Quant | Use Case | Key Optimizations |
| :--- | :--- | :--- | :--- |
| `linear_q5_k` | `Q5_K` (176 B / 256 elems) | `M = 1`, `M = 3`, `M = 4..16` | 128-bit `UInt32×4` header loads, 512 B channel-swizzle, `M=3` & `M=4` weight-reusing tiles |
| `linear_q6_k` | `Q6_K` (210 B / 256 elems) | `lm_head` (`M = 1, 3`) | 248k-vocab `Q6_K` `M=3` reads 417 MB ONCE (`2.00 ms` for 3 tokens vs `1.86 ms` for 1!) |
| `grouped_matmul_iq4_xs_swiglu` | `IQ4_XS` (136 B / 256 elems) | Decode / `M = 3` MoE gate+up+SwiGLU | 64 B LDS `iq4nl` LUT, fused gate+up+SwiGLU |
| `grouped_matmul_q4_k` | `Q4_K` (144 B / 256 elems) | Decode / `M = 3` MoE down | 128-bit `UInt32×4` header loads |
| `grouped_matmul_q5_k_swiglu` / `grouped_matmul_q5_k` | `Q5_K` | Layer-40 MTP MoE (`Q5_K` experts) | Direct zero-copy `Q5_K` expert execution |
| `qwen4_hc_up_q6k_collapse` | `Q6_K` padded to 216 B/row | HC-4 `hc_*_up` + gate collapse | 8 B aligned rows for 64-bit loads, `M=3` weight reuse |
| `qwen4_router_topk8_shgate` | `BF16` / `F32` | 1-warp/token fused router + shared expert | Softmax + top-8 + shared gate + shared SwiGLU in 1 launch |

### 3. Stage 6 High-Throughput Batched Prefill ([prefill_wmma.mojo](prefill_wmma.mojo))
| Op Name | Role | Key Optimizations |
| :--- | :--- | :--- |
| `dequant_q5_k_bf16` | `Q5_K[N, K_bytes]` → `BF16[K, N]` | `64×64` paired-nibble tiled transpose, `warp.broadcast` header (32× fewer header loads), 128 B coalesced BF16 stores (`22` VGPRs, `0` spills; `1.05 ms` on `12288×2048`) |
| `dequant_q6_k_bf16` | `Q6_K[N, ROW_BYTES]` → `BF16[K, N]` | `64×32` warp-broadcast transpose supporting both `210 B` tight and `216 B` padded rows (`19` VGPRs, `0` spills; `0.061 ms` on `8192×256`) |
| `qwen4_moe_group_tokens` | GPU counting sort + work-tile planner | 1-block (256-thread) deterministic LDS sort + 8-token work-tile decomposition (`tile_meta[512]`, mathematically `<= 480` tiles for `M=256`, eliminates straggler tail latency!) |
| `grouped_matmul_iq4_xs_swiglu_sorted` | Work-tiled 8-token `IQ4_XS` MoE | Branchless `cnt == 8` / `cnt <= 4` fast paths, 1-pass `x` loads, scatters directly to original slot order |
| `grouped_matmul_q4_k_sorted` | Work-tiled 8-token `Q4_K` MoE | Branchless 8-token weight reuse (`4.22 ms` uniform / `5.13 ms` skewed for full 256-token MoE!) |
| `qwen4_gdn_prefill_chunk` | 2-launch L2-hot GatedDeltaNet prefill | Replaces `2×M` kernel launches (512 launches/layer at `M=256`) with 2 launches keeping 2 MB `ssm_state` L2-hot (`2.44 ms/L` for 256 tokens) |

### 4. Stage 7 Native RDNA 3.5 `v_wmma_f32_16x16x16_bf16` Kernels ([gdn_wy_wmma.mojo](gdn_wy_wmma.mojo), [wmma_quant_gemm.mojo](wmma_quant_gemm.mojo))
| Op Name | Role | Key Optimizations |
| :--- | :--- | :--- |
| `qwen4_gdn_prefill_wy` | 32-token chunkwise parallel WY-form GatedDeltaNet | 26 native `v_wmma` instructions, updates `ssm_state` ONCE per 32 tokens (32× less L2 traffic; `0.77 ms` @ `M=256`, `1.73 ms` @ `M=512` — **3.3× faster**, `rel = 0.0023`) |
| `linear_int8_wmma` | Fused W8A16 dequant-in-WMMA GEMM | Zero temporary BF16 VRAM, L2-swizzled `M`-fastest `64×64` CTA (`1.42 ms` vs `1.79 ms` deq+matmul @ `M=512`, `rel = 0.000000`) |
| `linear_q5_k_wmma` | Fused Q5_K dequant-in-WMMA GEMM | Zero temporary BF16 VRAM, loads 16 B `h4` header once per 256 K-elems (`1.29 ms` @ `M=256`, `2.48 ms` @ `M=512`, `rel = 0.000000`) |
| `qwen4_moe_group_tokens_16` + `grouped_matmul_iq4_xs_swiglu_wmma` + `grouped_matmul_q4_k_wmma` | Native `16×16` WMMA MoE at `M = 512` | 16-token work tiles (`<= 496` tiles), 128-bit `IQ4_XS` load feeds 2 WMMAs (`4.24 ms` uniform / `5.49 ms` skewed for 512 tokens — **2.15×–2.78×** higher throughput!) |

### 5. Stage 8 Production 512K–1M Long-Context Engine ([qsa_sparse_attn.mojo](qsa_sparse_attn.mojo))
| Op Name | Role | Key Optimizations |
| :--- | :--- | :--- |
| `qwen4_qsa_sparse_attn` | Full Qwen4 QSA Sparse Token Indexer + Group-32 `q8_0` INT8 KV + On-the-Fly Float64-Phase RoPE | 0 MB RoPE table (exact past 1M+); single-warp `warp.max` group-32 `q8_0` INT8 KV (`17` VGPRs, 0 barriers for quant); 8-row ring buffer for zero-copy MTP rollback; 4-head ReLU block scorer (`35` VGPRs); 2-pass 256-bin LDS `ds_add_u32` histogram Top-512 selector (`22` VGPRs); 4-warp INT8 FlashDecoding GQA (`95` VGPRs, 0 spills, caps attended KV at `<= 2,051` tokens up to 1M+) |
| `qwen4_copy_prefix_i8` / `qwen4_copy_prefix_bf16` / `qwen4_copy_prefix_f32` | GPU-to-GPU dynamic paged KV capacity growth | Symbolic `"kv_cap"` / `"pool_cap"` MAX `BufferType` grows `4K → 16K → 64K → 256K → 512K → 1M` on GPU with **0 graph recompiles** (`51 ms` to 64K, `363 ms` to 512K, `870 ms` to 1M) |

### 6. Fused State, Attention, HC-4 & MTP Ops ([qwen4_ops.mojo](qwen4_ops.mojo))
- `qwen4_gqa_decode`: 4-warp 128-bit vectorized FlashDecoding GQA (`57` VGPRs, `0` spills, 1 barrier total, zero-barrier `warp.shuffle_xor` partial RoPE).
- `qwen4_gdn_fused_decode` / `qwen4_gdn_verify_m3`: Coalesced transposed GDN state `S[h, i, j]` + zero-copy pointer-swap rollback snapshots for speculative verification.
- `qwen4_hc_rmsnorm`, `qwen4_hc_down_inject_silu`, `qwen4_hc_gate_collapse`, `qwen4_hc_combine`, `qwen4_moe_sh_hc_combine`: Full HC-4 hyper-connection fusion across `M = 1, 3, 16, 256`.
- `qwen4_mtp_eh_norm_concat`: Batched (`M >= 1`) Layer-40 MTP input prep (used both in `M=1` draft and `M=256` batched MTP KV prefill!).

---

## Verified Performance (`Qwen4-35B-A3B`, 31 GB GGUF on `gfx1151`)

| Metric | MAX 27.1 + Mojo 1.4 (`custom_ops`, Stage 8) | `llama-router` Vulkan Baseline |
| :--- | :---: | :---: |
| **Single-token decode (`M=1`, 5→64)** | **`52.1–55.8 tok/s`** (`57.4` dense BF16) | `54.39 tok/s` (`llama-bench tg64`) |
| **Layer-40 MTP decode (`5→64`, `k=2`)** | **`87.26 tok/s`** (`64/64` exact, `84.8%` acc) | `82.78 tok/s` |
| **Layer-40 MTP decode @ ~20K ctx (`19,923→64`)** | **`67.00 tok/s`** (`2/2` buried needles exact!) | — |
| **Batched prefill (`512` chunk / `19,870` tok)** | **`982.4 tok/s`** (512) / **`725.4 tok/s`** (20K w/ MTP KV) | `973.7 tok/s` (short) |
| **Multi-turn prefix cache TTFT (`~20K` ctx)** | **`250.8 ms`** (live) / **`493.7 ms`** (ChatML `<think>` cp) vs `27.4 s` cold (**55×–109×**) | — |
| **Peak GPU VRAM (`4K` / `64K` / `512K` / `1M` cap)** | **`20.35 GB`** / **`21.11 GB`** / **`26.80 GB`** / **`33.30 GB`** (`q8_0` KV!) | `~43 GB` (`512K q8_0`) |

---

## Running the Standalone Unit Tests

No GGUF model files are needed — tests generate synthetic quantized blocks and verify numerical exactness on any MAX-supported GPU (`gfx1151` or `sm_89`):

```bash
.venv/bin/python tests/test_gguf_ops.py
```

To use these ops in any MAX Graph, pass `custom_extensions=[Path("path/to/custom_ops")]` to `Graph(...)` and invoke them via `ops.custom(...)` / `ops.inplace_custom(...)`.
