"""Full 40-layer + Layer-40 MTP Qwen4-35B-A3B MAX 27.1 + Mojo 1.4 Engine (Stage 8 — 512K/1M Production!).

Features:
  - 100% Native Zero-Copy GGUF on GPU (ZERO extra downloads; reads the existing 31 GB GGUF!):
      * 30x attn_qkv_gate + blk.40 MTP : native Mojo `linear_q5_k` / `linear_q5_k_wmma`
      * 80x hc_*_up + lm_head          : native Mojo `linear_q6_k` / `dequant_q6_k_bf16` + WMMA
      * 120x MoE experts               : native Mojo IQ4_XS + Q4_K (decode + M=512 WMMA-16 prefill!)
      * 302x Q8_0 + 11x QSA Indexer    : lossless direct Q8_0 / W8A16 (decode + WMMA prefill!)
  - Stage 8 Production 512K-1M Long-Context Engine:
      * On-the-fly Float64-phase partial RoPE (0 MB table, exact past 1M+ tokens!)
      * Dynamic Paged Symmetric INT8 KV Cache (starts at 4K = 20.1 GB, grows 4K->16K->64K->256K->512K->1M on GPU w/ 0 recompile!)
      * Native Qwen4 QSA Sparse Token Indexer (Top-512 4-tok blocks = <=2,051 attended tokens across all 10 Full-Attn + Layer-40 MTP!)
      * Multi-turn Prompt Prefix Caching (live continuation + 64 MB recurrent checkpoints -> 0-copy KV reuse!)
"""
from __future__ import annotations

import hashlib
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import max.engine as max_engine
import numpy as np
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, TensorValue, ops

from .gguf_loader import Qwen4GGUFLoader
from .vision import Qwen4VisionEncoder
from ...layers.fixed_point import CUSTOM_OPS_DIR, fixed_point_linear
from ...quant_utils import f32_to_bf16_u16

N_LAYERS = 40
FULL_ATTN_LAYERS = frozenset(i for i in range(N_LAYERS) if (i + 1) % 4 == 0)
PLE_LAYER = 1
MTP_LAYER = 40
IMAGE_PAD_ID = 248056

H = 2048
HC = 4
HC_DIM = HC * H  # 8192
HC_LR = 256
E = 256
TOP_K = 8
MOE_INTER = 512
SH_INTER = 512

GDN_HK = 16
GDN_HV = 32
GDN_D = 128
GDN_CONV_C = GDN_HK * GDN_D * 2 + GDN_HV * GDN_D  # 8192
GDN_Z_DIM = GDN_HV * GDN_D  # 4096
GDN_QKVZ = GDN_CONV_C + GDN_Z_DIM  # 12288

ATTN_HQ = 16
ATTN_HKV = 2
ATTN_D = 256
ATTN_QKV = ATTN_HQ * ATTN_D * 2 + ATTN_HKV * ATTN_D * 2  # 9216
IDX_HEADS = 4
IDX_DIM = 128
IDX_QK = IDX_HEADS * IDX_DIM + IDX_DIM  # 640 = fused [q_idx(512); k_idx(128)]
TOP_POOLS = 512
INITIAL_KV_CAP = 4096
ROPE_DIM = 64
ROPE_HALF = 32
ROPE_THETA = 10_000_000.0
VOCAB = 248320
EPS = 1e-6

# Raw GGUF row byte widths
Q5K_H_BYTES = (H // 256) * 176           # 1408 (K=2048)
Q5K_LR_BYTES = (HC_LR // 256) * 176      # 176  (K=256)
Q5K_2H_BYTES = (2 * H // 256) * 176      # 2816 (K=4096, blk.40 eh_proj)
Q5K_I_BYTES = (MOE_INTER // 256) * 176   # 352  (K=512, blk.40 MoE down)
Q6K_LR_BYTES = (HC_LR // 256) * 210      # 210  (K=256)
Q6K_LR_ALIGNED = 216                     # 8-byte aligned row stride for 64-bit loads
Q6K_H_BYTES = (H // 256) * 210           # 1680 (K=2048)
IQ4_H_BYTES = (H // 256) * 136           # 1088 (K=2048)
Q4K_I_BYTES = (MOE_INTER // 256) * 144   # 288  (K=512)
RSH_N = E + SH_INTER * 2                 # 1280 = fused [router(256); sh_g(512); sh_u(512)]


def _rms_norm_f32(x: TensorValue, weight_f32: TensorValue, eps: float = EPS) -> TensorValue:
    xf = ops.cast(x, DType.float32)
    var = ops.mean(xf * xf, axis=-1)
    inv = ops.rsqrt(var + eps)
    return xf * inv * weight_f32


def _hc_mix_q6k(
    streams: TensorValue,
    w_norm_f32: TensorValue,
    w_down_q: TensorValue,
    w_down_s: TensorValue,
    w_up_q6k: TensorValue,
    M: int = 1,
) -> tuple[TensorValue, TensorValue]:
    """100% Fused Mojo HC-4 pre-mix (supports M=1, M=3 weight-reusing, M=4+!)."""
    dev = DeviceRef.GPU()
    xn = ops.custom(
        "qwen4_hc_rmsnorm",
        device=dev,
        values=[streams, w_norm_f32],
        out_types=[TensorType(DType.bfloat16, (M, HC_DIM), dev)],
    )[0]
    inj_shape = (HC,) if M == 1 else (M, HC)
    lo_silu, inject = ops.custom(
        "qwen4_hc_down_inject_silu",
        device=dev,
        values=[xn, w_down_q, w_down_s],
        out_types=[
            TensorType(DType.bfloat16, (M, HC_LR), dev),
            TensorType(DType.float32, inj_shape, dev),
        ],
    )
    mixed = ops.custom(
        "qwen4_hc_up_q6k_collapse",
        device=dev,
        values=[xn, lo_silu, w_up_q6k],
        out_types=[TensorType(DType.bfloat16, (M, H), dev)],
    )[0]
    return mixed, inject


def _hc_mix_q5k(
    streams: TensorValue,
    w_norm_f32: TensorValue,
    w_down_q: TensorValue,
    w_down_s: TensorValue,
    w_up_q5k: TensorValue,
) -> tuple[TensorValue, TensorValue]:
    """HC-4 pre-mix for Layer-40 MTP (where hc_*_up is Q5_K instead of Q6_K!)."""
    dev = DeviceRef.GPU()
    xn = ops.custom(
        "qwen4_hc_rmsnorm",
        device=dev,
        values=[streams, w_norm_f32],
        out_types=[TensorType(DType.bfloat16, (1, HC_DIM), dev)],
    )[0]
    lo_silu, inject = ops.custom(
        "qwen4_hc_down_inject_silu",
        device=dev,
        values=[xn, w_down_q, w_down_s],
        out_types=[
            TensorType(DType.bfloat16, (1, HC_LR), dev),
            TensorType(DType.float32, (HC,), dev),
        ],
    )
    gate = ops.custom(
        "linear_q5_k",
        device=dev,
        values=[lo_silu, w_up_q5k],
        out_types=[TensorType(DType.bfloat16, (1, HC_DIM), dev)],
    )[0]
    mixed = ops.custom(
        "qwen4_hc_gate_collapse",
        device=dev,
        values=[xn, gate],
        out_types=[TensorType(DType.bfloat16, (1, H), dev)],
    )[0]
    return mixed, inject


def _hc_combine(streams: TensorValue, block_out: TensorValue, inject: TensorValue, M: int = 1) -> TensorValue:
    dev = DeviceRef.GPU()
    return ops.custom(
        "qwen4_hc_combine",
        device=dev,
        values=[streams, block_out, inject],
        out_types=[TensorType(DType.bfloat16, (M, HC, H), dev)],
    )[0]


def _moe_and_shared_ffn_hc_combine(
    streams: TensorValue,
    ffn_inj: TensorValue,
    cur: TensorValue,
    rsh_q: TensorValue,
    rsh_s: TensorValue,
    wg_iq4: TensorValue,
    wu_iq4: TensorValue,
    wd_q4k: TensorValue,
    offs_const: TensorValue,
    sh_d_q: TensorValue,
    sh_d_s: TensorValue,
    sh_gate_w: TensorValue,
    M: int = 1,
) -> TensorValue:
    """100% Fused MoE + Shared Expert + HC-4 residual combine for ANY M >= 1!"""
    dev = DeviceRef.GPU()
    n_slots = M * TOP_K
    rsh = fixed_point_linear(cur, rsh_q, rsh_s, RSH_N, bits=8)
    top_vals, ids_i32, sh_gate, sh_mid = ops.custom(
        "qwen4_router_topk8_shgate",
        device=dev,
        values=[rsh, cur, sh_gate_w],
        out_types=[
            TensorType(DType.float32, (n_slots,), dev),
            TensorType(DType.int32, (n_slots,), dev),
            TensorType(DType.float32, (M,), dev),
            TensorType(DType.bfloat16, (M, SH_INTER), dev),
        ],
    )

    mid = ops.custom(
        "grouped_matmul_iq4_xs_swiglu",
        device=dev,
        values=[cur, wg_iq4, wu_iq4, offs_const, ids_i32],
        out_types=[TensorType(DType.bfloat16, (n_slots, MOE_INTER), dev)],
    )[0]
    exp_out = ops.custom(
        "grouped_matmul_q4_k",
        device=dev,
        values=[mid, wd_q4k, offs_const, ids_i32],
        out_types=[TensorType(DType.bfloat16, (n_slots, H), dev)],
    )[0]
    sh_out = fixed_point_linear(sh_mid, sh_d_q, sh_d_s, H, bits=8)

    return ops.custom(
        "qwen4_moe_sh_hc_combine",
        device=dev,
        values=[streams, exp_out, top_vals, sh_out, sh_gate, ffn_inj],
        out_types=[TensorType(DType.bfloat16, (M, HC, H), dev)],
    )[0]


def _wmma_linear_w8(x: TensorValue, w_q: TensorValue, w_s: TensorValue, out_features: int) -> TensorValue:
    """Stage 7 Fused W8A16 WMMA linear (0 temp VRAM on M>=256, N>=512; deq+matmul otherwise)."""
    dev = DeviceRef.GPU()
    M = int(x.shape[0])
    if M >= 256 and out_features >= 512:
        return ops.custom(
            "linear_int8_wmma",
            device=dev,
            values=[x, w_q, w_s],
            out_types=[TensorType(DType.bfloat16, (M, out_features), dev)],
        )[0]
    return fixed_point_linear(x, w_q, w_s, out_features, bits=8, use_wmma_prefill=True)


def _wmma_linear_q5k(x: TensorValue, w_q5k: TensorValue, out_features: int) -> TensorValue:
    """Stage 7 Fused Q5_K WMMA linear (0 temp VRAM on M>=128; deq+matmul for small M)."""
    dev = DeviceRef.GPU()
    M = int(x.shape[0])
    if M >= 128:
        return ops.custom(
            "linear_q5_k_wmma",
            device=dev,
            values=[x, w_q5k],
            out_types=[TensorType(DType.bfloat16, (M, out_features), dev)],
        )[0]
    K = x.shape[1]
    w_t = ops.custom(
        "dequant_q5_k_bf16",
        device=dev,
        values=[w_q5k],
        out_types=[TensorType(DType.bfloat16, (K, out_features), dev)],
    )[0]
    return ops.matmul(x, w_t)


def _wmma_linear_q6k(x: TensorValue, w_q6k: TensorValue, out_features: int) -> TensorValue:
    """WMMA BF16 linear from raw Q6_K weights (210B or 216B padded) via fused tiled dequant+transpose."""
    dev = DeviceRef.GPU()
    K = x.shape[1]
    w_t = ops.custom(
        "dequant_q6_k_bf16",
        device=dev,
        values=[w_q6k],
        out_types=[TensorType(DType.bfloat16, (K, out_features), dev)],
    )[0]
    return ops.matmul(x, w_t)


def _hc_mix_wmma_q6k(
    streams: TensorValue,
    w_norm_f32: TensorValue,
    w_down_q: TensorValue,
    w_down_s: TensorValue,
    w_up_q6k: TensorValue,
    M: int,
) -> tuple[TensorValue, TensorValue]:
    """WMMA BF16 HC-4 pre-mix for batched prefill (M >= 64)."""
    dev = DeviceRef.GPU()
    xn = ops.custom(
        "qwen4_hc_rmsnorm",
        device=dev,
        values=[streams, w_norm_f32],
        out_types=[TensorType(DType.bfloat16, (M, HC_DIM), dev)],
    )[0]
    di = fixed_point_linear(xn, w_down_q, w_down_s, HC_LR + HC, bits=8, use_wmma_prefill=True)
    di_f32 = ops.cast(di, DType.float32) * 0.25
    lo_f32, inject = ops.split(di_f32, [HC_LR, HC], axis=-1)
    lo_silu = ops.cast(ops.silu(lo_f32), DType.bfloat16)
    gate = _wmma_linear_q6k(lo_silu, w_up_q6k, HC_DIM)
    mixed = ops.custom(
        "qwen4_hc_gate_collapse",
        device=dev,
        values=[xn, gate],
        out_types=[TensorType(DType.bfloat16, (M, H), dev)],
    )[0]
    return mixed, inject


def _hc_mix_wmma_q5k(
    streams: TensorValue,
    w_norm_f32: TensorValue,
    w_down_q: TensorValue,
    w_down_s: TensorValue,
    w_up_q5k: TensorValue,
    M: int,
) -> tuple[TensorValue, TensorValue]:
    """WMMA BF16 HC-4 pre-mix for Layer-40 MTP KV prefill (where hc_up is Q5_K)."""
    dev = DeviceRef.GPU()
    xn = ops.custom(
        "qwen4_hc_rmsnorm",
        device=dev,
        values=[streams, w_norm_f32],
        out_types=[TensorType(DType.bfloat16, (M, HC_DIM), dev)],
    )[0]
    di = fixed_point_linear(xn, w_down_q, w_down_s, HC_LR + HC, bits=8, use_wmma_prefill=True)
    di_f32 = ops.cast(di, DType.float32) * 0.25
    lo_f32, inject = ops.split(di_f32, [HC_LR, HC], axis=-1)
    lo_silu = ops.cast(ops.silu(lo_f32), DType.bfloat16)
    gate = _wmma_linear_q5k(lo_silu, w_up_q5k, HC_DIM)
    mixed = ops.custom(
        "qwen4_hc_gate_collapse",
        device=dev,
        values=[xn, gate],
        out_types=[TensorType(DType.bfloat16, (M, H), dev)],
    )[0]
    return mixed, inject


def _moe_and_shared_ffn_hc_combine_sorted(
    streams: TensorValue,
    ffn_inj: TensorValue,
    cur: TensorValue,
    rsh_q: TensorValue,
    rsh_s: TensorValue,
    wg_iq4: TensorValue,
    wu_iq4: TensorValue,
    wd_q4k: TensorValue,
    sh_d_q: TensorValue,
    sh_d_s: TensorValue,
    sh_gate_w: TensorValue,
    M: int,
) -> TensorValue:
    """Stage 7 Native RDNA 3.5 WMMA-16 MoE (M>=256) + WMMA shared expert + HC-4 combine!"""
    dev = DeviceRef.GPU()
    n_slots = M * TOP_K
    rsh = _wmma_linear_w8(cur, rsh_q, rsh_s, RSH_N)
    top_vals, ids_i32, sh_gate, sh_mid = ops.custom(
        "qwen4_router_topk8_shgate",
        device=dev,
        values=[rsh, cur, sh_gate_w],
        out_types=[
            TensorType(DType.float32, (n_slots,), dev),
            TensorType(DType.int32, (n_slots,), dev),
            TensorType(DType.float32, (M,), dev),
            TensorType(DType.bfloat16, (M, SH_INTER), dev),
        ],
    )
    if M >= 256:
        tile_meta, sorted_slots = ops.custom(
            "qwen4_moe_group_tokens_16",
            device=dev,
            values=[ids_i32],
            out_types=[
                TensorType(DType.uint32, (512,), dev),
                TensorType(DType.int32, (n_slots,), dev),
            ],
        )
        mid = ops.custom(
            "grouped_matmul_iq4_xs_swiglu_wmma",
            device=dev,
            values=[cur, wg_iq4, wu_iq4, tile_meta, sorted_slots],
            out_types=[TensorType(DType.bfloat16, (n_slots, MOE_INTER), dev)],
        )[0]
        exp_out = ops.custom(
            "grouped_matmul_q4_k_wmma",
            device=dev,
            values=[mid, wd_q4k, tile_meta, sorted_slots],
            out_types=[TensorType(DType.bfloat16, (n_slots, H), dev)],
        )[0]
    else:
        tile_meta, sorted_slots = ops.custom(
            "qwen4_moe_group_tokens",
            device=dev,
            values=[ids_i32],
            out_types=[
                TensorType(DType.uint32, (512,), dev),
                TensorType(DType.int32, (n_slots,), dev),
            ],
        )
        mid = ops.custom(
            "grouped_matmul_iq4_xs_swiglu_sorted",
            device=dev,
            values=[cur, wg_iq4, wu_iq4, tile_meta, sorted_slots],
            out_types=[TensorType(DType.bfloat16, (n_slots, MOE_INTER), dev)],
        )[0]
        exp_out = ops.custom(
            "grouped_matmul_q4_k_sorted",
            device=dev,
            values=[mid, wd_q4k, tile_meta, sorted_slots],
            out_types=[TensorType(DType.bfloat16, (n_slots, H), dev)],
        )[0]
    sh_out = _wmma_linear_w8(sh_mid, sh_d_q, sh_d_s, H)
    return ops.custom(
        "qwen4_moe_sh_hc_combine",
        device=dev,
        values=[streams, exp_out, top_vals, sh_out, sh_gate, ffn_inj],
        out_types=[TensorType(DType.bfloat16, (M, HC, H), dev)],
    )[0]


def _build_ple_graph(M: int = 1) -> Graph:
    """Layer-1 PLE graph using fast Mojo W8A16 key/val projections (WMMA for M >= 64!)."""
    dev = DeviceRef.GPU()
    use_wmma = M >= 64
    with Graph(
        f"qwen4_ple_m{M}",
        input_types=[
            TensorType(DType.bfloat16, (M, HC, H), dev),
            TensorType(DType.bfloat16, (M, H), dev),
            TensorType(DType.float32, (9, HC_DIM), dev),
            TensorType(DType.int8, (HC_DIM, H), dev),
            TensorType(DType.bfloat16, (HC_DIM, H // 32), dev),
            TensorType(DType.int8, (H, H), dev),
            TensorType(DType.bfloat16, (H, H // 32), dev),
            TensorType(DType.float32, (HC, H), dev),
            TensorType(DType.float32, (HC, H), dev),
            TensorType(DType.float32, (HC, H), dev),
            TensorType(DType.float32, (HC_DIM, 4), dev),
        ],
        custom_extensions=[CUSTOM_OPS_DIR],
    ) as g:
        streams, ple_emb, hist, wk_q, wk_s, wv_q, wv_s, n_key, n_qry, n_conv, w_conv = g.inputs
        key = fixed_point_linear(ple_emb, wk_q, wk_s, HC_DIM, bits=8, use_wmma_prefill=use_wmma)
        val = fixed_point_linear(ple_emb, wv_q, wv_s, H, bits=8, use_wmma_prefill=use_wmma)

        k_n = _rms_norm_f32(ops.reshape(key, (M, HC, H)), n_key)
        q_n = _rms_norm_f32(streams, n_qry)

        s = ops.sum(k_n * q_n, axis=-1) * (1.0 / math.sqrt(H))
        abs_s = ops.abs(s)
        mag = ops.sqrt(ops.max(abs_s, ops.constant(1e-6, DType.float32, dev)))
        sgn = ops.where(s >= 0.0, ops.constant(1.0, DType.float32, dev), ops.constant(-1.0, DType.float32, dev))
        sgn = ops.where(s == 0.0, ops.constant(0.0, DType.float32, dev), sgn)
        gate = ops.sigmoid(sgn * mag)

        v3 = ops.broadcast_to(ops.reshape(ops.cast(val, DType.float32), (M, 1, H)), (M, HC, H))
        gated = v3 * gate

        normed = ops.reshape(_rms_norm_f32(gated, n_conv), (M, HC_DIM))
        full_hist = ops.concat([hist, normed], axis=0)  # [9 + M, HC_DIM]

        w0 = ops.reshape(w_conv[:, 0:1], (1, HC_DIM))
        w1 = ops.reshape(w_conv[:, 1:2], (1, HC_DIM))
        w2 = ops.reshape(w_conv[:, 2:3], (1, HC_DIM))
        w3 = ops.reshape(w_conv[:, 3:4], (1, HC_DIM))
        t0 = full_hist[0:M, :]
        t1 = full_hist[3 : 3 + M, :]
        t2 = full_hist[6 : 6 + M, :]
        t3 = full_hist[9 : 9 + M, :]
        conv_out = ops.reshape(ops.silu(t0 * w0 + t1 * w1 + t2 * w2 + t3 * w3), (M, HC, H))

        out_streams = ops.cast(ops.cast(streams, DType.float32) + gated + conv_out, DType.bfloat16)
        if M == 3:
            # Return all 3 shifted 9-row histories for zero-recompute rollback!
            g.output(out_streams, full_hist[1:10, :], full_hist[2:11, :], full_hist[3:12, :])
        elif M == 4:
            # Return all 4 shifted 9-row histories for k_draft=3 zero-recompute rollback!
            g.output(out_streams, full_hist[1:10, :], full_hist[2:11, :], full_hist[3:12, :], full_hist[4:13, :])
        else:
            g.output(out_streams, full_hist[M : M + 9, :])
    return g


def _gdn_weight_types(M: int) -> list[Any]:
    dev = DeviceRef.GPU()
    n_slots = M * TOP_K
    return [
        # HC Attn (0..3)
        TensorType(DType.float32, (HC, H), dev),
        TensorType(DType.int8, (HC_LR + HC, HC_DIM), dev),
        TensorType(DType.bfloat16, (HC_LR + HC, HC_DIM // 32), dev),
        TensorType(DType.uint8, (HC_DIM, Q6K_LR_ALIGNED), dev),
        # GDN weights (4..12)
        TensorType(DType.uint8, (GDN_QKVZ, Q5K_H_BYTES), dev),
        TensorType(DType.int8, (GDN_HV * 2, H), dev),
        TensorType(DType.bfloat16, (GDN_HV * 2, H // 32), dev),
        TensorType(DType.float32, (GDN_HV,), dev),
        TensorType(DType.float32, (GDN_HV,), dev),
        TensorType(DType.float32, (GDN_CONV_C, 4), dev),
        TensorType(DType.float32, (GDN_D,), dev),
        TensorType(DType.int8, (H, GDN_Z_DIM), dev),
        TensorType(DType.bfloat16, (H, GDN_Z_DIM // 32), dev),
        # HC FFN (13..16)
        TensorType(DType.float32, (HC, H), dev),
        TensorType(DType.int8, (HC_LR + HC, HC_DIM), dev),
        TensorType(DType.bfloat16, (HC_LR + HC, HC_DIM // 32), dev),
        TensorType(DType.uint8, (HC_DIM, Q6K_LR_ALIGNED), dev),
        # Fused RSH + MoE + Shared-Down (17..25)
        TensorType(DType.int8, (RSH_N, H), dev),
        TensorType(DType.bfloat16, (RSH_N, H // 32), dev),
        TensorType(DType.uint8, (E, MOE_INTER, IQ4_H_BYTES), dev),
        TensorType(DType.uint8, (E, MOE_INTER, IQ4_H_BYTES), dev),
        TensorType(DType.uint8, (E, H, Q4K_I_BYTES), dev),
        TensorType(DType.uint32, (n_slots + 1,), dev),
        TensorType(DType.int8, (H, SH_INTER), dev),
        TensorType(DType.bfloat16, (H, SH_INTER // 32), dev),
        TensorType(DType.float32, (H,), dev),
    ]


def _qsa_state_types() -> list[Any]:
    """Symbolic-capacity Stage 8 group-32 q8_0 INT8 KV + QSA Indexer Pool buffer types (0 recompile on growth!)."""
    dev = DeviceRef.GPU()
    return [
        BufferType(DType.int8, ("kv_cap", ATTN_HKV, ATTN_D), dev),          # 0: k_cache_q
        BufferType(DType.bfloat16, ("kv_cap", ATTN_HKV, ATTN_D // 32), dev),# 1: k_cache_s (group-32!)
        BufferType(DType.int8, ("kv_cap", ATTN_HKV, ATTN_D), dev),          # 2: v_cache_q
        BufferType(DType.bfloat16, ("kv_cap", ATTN_HKV, ATTN_D // 32), dev),# 3: v_cache_s (group-32!)
        BufferType(DType.float32, (8, IDX_DIM), dev),                       # 4: idx_k_tail (ring-8!)
        BufferType(DType.int8, ("pool_cap", IDX_DIM), dev),                 # 5: idx_k_pool_q
        BufferType(DType.bfloat16, ("pool_cap", IDX_DIM // 32), dev),       # 6: idx_k_pool_s (group-32!)
        BufferType(DType.float32, (64, "pool_cap"), dev),                   # 7: score_scratch (shared!)
        BufferType(DType.int32, (64, TOP_POOLS), dev),                      # 8: sel_scratch   (shared!)
    ]


def _build_copy_prefix_graph(op_name: str, dtype: DType, rank: int, name: str) -> Graph:
    """Tiny GPU-to-GPU prefix copy graph for zero-recompile dynamic paged KV growth."""
    dev = DeviceRef.GPU()
    dst_dims = tuple(f"d{i}" for i in range(rank))
    src_dims = tuple(f"s{i}" for i in range(rank))
    with Graph(
        name,
        input_types=[BufferType(dtype, dst_dims, dev), TensorType(dtype, src_dims, dev)],
        custom_extensions=[CUSTOM_OPS_DIR],
    ) as g:
        ops.inplace_custom(op_name, device=dev, values=list(g.inputs), out_types=[])
        g.output(ops.constant(0, DType.int32, DeviceRef.CPU()))
    return g


def _attn_weight_types(M: int) -> list[Any]:
    dev = DeviceRef.GPU()
    n_slots = M * TOP_K
    return [
        # HC Attn (0..3)
        TensorType(DType.float32, (HC, H), dev),
        TensorType(DType.int8, (HC_LR + HC, HC_DIM), dev),
        TensorType(DType.bfloat16, (HC_LR + HC, HC_DIM // 32), dev),
        TensorType(DType.uint8, (HC_DIM, Q6K_LR_ALIGNED), dev),
        # Full Attn (4..9)
        TensorType(DType.int8, (ATTN_QKV, H), dev),
        TensorType(DType.bfloat16, (ATTN_QKV, H // 32), dev),
        TensorType(DType.float32, (ATTN_D,), dev),
        TensorType(DType.float32, (ATTN_D,), dev),
        TensorType(DType.int8, (H, ATTN_HQ * ATTN_D), dev),
        TensorType(DType.bfloat16, (H, ATTN_HQ * ATTN_D // 32), dev),
        # QSA Indexer (10..13)
        TensorType(DType.int8, (IDX_QK, H), dev),
        TensorType(DType.bfloat16, (IDX_QK, H // 32), dev),
        TensorType(DType.float32, (IDX_DIM,), dev),
        TensorType(DType.float32, (IDX_DIM,), dev),
        # HC FFN (14..17)
        TensorType(DType.float32, (HC, H), dev),
        TensorType(DType.int8, (HC_LR + HC, HC_DIM), dev),
        TensorType(DType.bfloat16, (HC_LR + HC, HC_DIM // 32), dev),
        TensorType(DType.uint8, (HC_DIM, Q6K_LR_ALIGNED), dev),
        # Fused RSH + MoE + Shared-Down (18..26)
        TensorType(DType.int8, (RSH_N, H), dev),
        TensorType(DType.bfloat16, (RSH_N, H // 32), dev),
        TensorType(DType.uint8, (E, MOE_INTER, IQ4_H_BYTES), dev),
        TensorType(DType.uint8, (E, MOE_INTER, IQ4_H_BYTES), dev),
        TensorType(DType.uint8, (E, H, Q4K_I_BYTES), dev),
        TensorType(DType.uint32, (n_slots + 1,), dev),
        TensorType(DType.int8, (H, SH_INTER), dev),
        TensorType(DType.bfloat16, (H, SH_INTER // 32), dev),
        TensorType(DType.float32, (H,), dev),
    ]


def _gdn_layer_body(
    streams: TensorValue,
    state_bufs: list[Any],
    w: list[Any],
    M: int,
    verify_snapshots: bool,
) -> TensorValue:
    dev = DeviceRef.GPU()
    cur, attn_inj = _hc_mix_q6k(streams, w[0], w[1], w[2], w[3], M=M)
    qkvz = ops.custom(
        "linear_q5_k",
        device=dev,
        values=[cur, w[4]],
        out_types=[TensorType(DType.bfloat16, (M, GDN_QKVZ), dev)],
    )[0]
    ba = fixed_point_linear(cur, w[5], w[6], GDN_HV * 2, bits=8)

    if verify_snapshots and M == 3:
        conv_st, c0, c1, ssm_st, s0, s1 = state_bufs
        final_in = ops.inplace_custom(
            "qwen4_gdn_verify_m3",
            device=dev,
            values=[conv_st, c0, c1, ssm_st, s0, s1, qkvz, ba, w[9], w[7], w[8], w[10]],
            out_types=[TensorType(DType.bfloat16, (M, GDN_Z_DIM), dev)],
        )[0]
    elif verify_snapshots and M == 4:
        conv_st, c0, c1, c2, ssm_st, s0, s1, s2 = state_bufs
        final_in = ops.inplace_custom(
            "qwen4_gdn_verify_m4",
            device=dev,
            values=[conv_st, c0, c1, c2, ssm_st, s0, s1, s2, qkvz, ba, w[9], w[7], w[8], w[10]],
            out_types=[TensorType(DType.bfloat16, (M, GDN_Z_DIM), dev)],
        )[0]
    elif M == 1:
        conv_st, ssm_st = state_bufs
        final_in = ops.inplace_custom(
            "qwen4_gdn_fused_decode",
            device=dev,
            values=[conv_st, ssm_st, qkvz, ba, w[9], w[7], w[8], w[10]],
            out_types=[TensorType(DType.bfloat16, (1, GDN_Z_DIM), dev)],
        )[0]
    else:
        conv_st, ssm_st = state_bufs
        final_in = ops.inplace_custom(
            "qwen4_gdn_prefill_multi",
            device=dev,
            values=[conv_st, ssm_st, qkvz, ba, w[9], w[7], w[8], w[10]],
            out_types=[TensorType(DType.bfloat16, (M, GDN_Z_DIM), dev)],
        )[0]

    attn_res = fixed_point_linear(final_in, w[11], w[12], H, bits=8)
    streams = _hc_combine(streams, attn_res, attn_inj, M=M)

    cur_ffn, ffn_inj = _hc_mix_q6k(streams, w[13], w[14], w[15], w[16], M=M)
    return _moe_and_shared_ffn_hc_combine(
        streams, ffn_inj, cur_ffn,
        w[17], w[18], w[19], w[20], w[21], w[22], w[23], w[24], w[25], M=M,
    )


def _attn_layer_body(
    streams: TensorValue,
    qsa_bufs: list[Any],
    pos_t: TensorValue,
    w: list[Any],
    M: int,
    pos_thw: TensorValue | None = None,
) -> TensorValue:
    dev = DeviceRef.GPU()
    cur, attn_inj = _hc_mix_q6k(streams, w[0], w[1], w[2], w[3], M=M)
    qkv_all = fixed_point_linear(cur, w[4], w[5], ATTN_QKV, bits=8)
    qk_idx = fixed_point_linear(cur, w[10], w[11], IDX_QK, bits=8)
    if pos_thw is not None:
        gated_attn = ops.inplace_custom(
            "qwen4_qsa_sparse_attn_mrope",
            device=dev,
            values=[*qsa_bufs, qkv_all, qk_idx, w[6], w[7], w[12], w[13], pos_t, pos_thw],
            out_types=[TensorType(DType.bfloat16, (M, ATTN_HQ * ATTN_D), dev)],
        )[0]
    else:
        gated_attn = ops.inplace_custom(
            "qwen4_qsa_sparse_attn",
            device=dev,
            values=[*qsa_bufs, qkv_all, qk_idx, w[6], w[7], w[12], w[13], pos_t],
            out_types=[TensorType(DType.bfloat16, (M, ATTN_HQ * ATTN_D), dev)],
        )[0]
    attn_res = fixed_point_linear(gated_attn, w[8], w[9], H, bits=8)
    streams = _hc_combine(streams, attn_res, attn_inj, M=M)

    cur_ffn, ffn_inj = _hc_mix_q6k(streams, w[14], w[15], w[16], w[17], M=M)
    return _moe_and_shared_ffn_hc_combine(
        streams, ffn_inj, cur_ffn,
        w[18], w[19], w[20], w[21], w[22], w[23], w[24], w[25], w[26], M=M,
    )


def _gdn_state_types(M: int, verify_snapshots: bool) -> list[Any]:
    dev = DeviceRef.GPU()
    if verify_snapshots and M == 3:
        return [
            BufferType(DType.float32, (4, GDN_CONV_C), dev),
            BufferType(DType.float32, (4, GDN_CONV_C), dev),
            BufferType(DType.float32, (4, GDN_CONV_C), dev),
            BufferType(DType.float32, (GDN_HV, GDN_D, GDN_D), dev),
            BufferType(DType.float32, (GDN_HV, GDN_D, GDN_D), dev),
            BufferType(DType.float32, (GDN_HV, GDN_D, GDN_D), dev),
        ]
    if verify_snapshots and M == 4:
        return [
            BufferType(DType.float32, (4, GDN_CONV_C), dev),
            BufferType(DType.float32, (4, GDN_CONV_C), dev),
            BufferType(DType.float32, (4, GDN_CONV_C), dev),
            BufferType(DType.float32, (4, GDN_CONV_C), dev),
            BufferType(DType.float32, (GDN_HV, GDN_D, GDN_D), dev),
            BufferType(DType.float32, (GDN_HV, GDN_D, GDN_D), dev),
            BufferType(DType.float32, (GDN_HV, GDN_D, GDN_D), dev),
            BufferType(DType.float32, (GDN_HV, GDN_D, GDN_D), dev),
        ]
    return [
        BufferType(DType.float32, (4, GDN_CONV_C), dev),
        BufferType(DType.float32, (GDN_HV, GDN_D, GDN_D), dev),
    ]


def _build_gdn_layer_graph(M: int = 1, verify_snapshots: bool = False) -> Graph:
    """Native GGUF GatedDeltaNet layer for M=1 decode, M=3/M=4 MTP verify, or M=16 prefill."""
    dev = DeviceRef.GPU()
    st_types = _gdn_state_types(M, verify_snapshots)
    w_types = _gdn_weight_types(M)
    base_inputs: list[Any] = [TensorType(DType.bfloat16, (M, HC, H), dev)] + st_types
    off = len(base_inputs)
    gname = f"qwen4_gdn_m{M}_{'ver' if verify_snapshots else 'std'}"
    with Graph(gname, input_types=base_inputs + w_types, custom_extensions=[CUSTOM_OPS_DIR]) as g:
        inp = list(g.inputs)
        # Reorder state bufs for M=3/M=4 compatibility: (conv_st, snaps..., ssm_st, snaps...)
        streams = _gdn_layer_body(inp[0], inp[1:off], inp[off:], M=M, verify_snapshots=verify_snapshots)
        g.output(streams)
    return g


def _build_attn_layer_graph(M: int = 1, mrope: bool = False) -> Graph:
    """Native GGUF Full-Attention layer w/ QSA Sparse Indexer + Dynamic INT8 KV (symbolic capacity!)."""
    dev = DeviceRef.GPU()
    qsa_t = _qsa_state_types()
    base_inputs: list[Any] = [TensorType(DType.bfloat16, (M, HC, H), dev)] + qsa_t + [TensorType(DType.int32, ("p_len",), dev)]
    if mrope:
        base_inputs.append(TensorType(DType.int32, (M, 3), dev))
    n_qsa = len(qsa_t)
    w_off = 3 + n_qsa if mrope else 2 + n_qsa
    gname = f"qwen4_attn_{'mrope_' if mrope else ''}m{M}"
    with Graph(gname, input_types=base_inputs + _attn_weight_types(M), custom_extensions=[CUSTOM_OPS_DIR]) as g:
        inp = list(g.inputs)
        pos_thw = inp[2 + n_qsa] if mrope else None
        streams = _attn_layer_body(inp[0], inp[1 : 1 + n_qsa], inp[1 + n_qsa], inp[w_off:], M=M, pos_thw=pos_thw)
        g.output(streams)
    return g


def _build_superblock_graph(M: int = 1, verify_snapshots: bool = False) -> Graph:
    """Stage 8 Fused 4-Layer Super-Block (3x GDN + 1x QSA Sparse Full-Attn in ONE MAX Graph!)."""
    dev = DeviceRef.GPU()
    st_types = _gdn_state_types(M, verify_snapshots)
    n_st = len(st_types)
    qsa_t = _qsa_state_types()
    n_qsa = len(qsa_t)
    gdn_wt = _gdn_weight_types(M)
    attn_wt = _attn_weight_types(M)
    n_gw = len(gdn_wt)
    n_aw = len(attn_wt)

    inputs: list[Any] = [TensorType(DType.bfloat16, (M, HC, H), dev)]
    for _ in range(3):
        inputs.extend(st_types)
    inputs.extend(qsa_t)
    inputs.append(TensorType(DType.int32, ("p_len",), dev))
    for _ in range(3):
        inputs.extend(gdn_wt)
    inputs.extend(attn_wt)

    gname = f"qwen4_super4_m{M}_{'ver' if verify_snapshots else 'std'}"
    with Graph(gname, input_types=inputs, custom_extensions=[CUSTOM_OPS_DIR]) as g:
        inp = list(g.inputs)
        streams = inp[0]
        p = 1
        g_states = [inp[p + j * n_st : p + (j + 1) * n_st] for j in range(3)]
        p += 3 * n_st
        qsa_bufs = inp[p : p + n_qsa]
        p += n_qsa
        pos_t = inp[p]
        p += 1
        g_weights = [inp[p + j * n_gw : p + (j + 1) * n_gw] for j in range(3)]
        p += 3 * n_gw
        a_weights = inp[p : p + n_aw]

        for j in range(3):
            streams = _gdn_layer_body(streams, g_states[j], g_weights[j], M=M, verify_snapshots=verify_snapshots)
        streams = _attn_layer_body(streams, qsa_bufs, pos_t, a_weights, M=M)
        g.output(streams)
    return g


def _build_gdn_wmma_prefill_graph(M: int = 128) -> Graph:
    """Stage 6 Hybrid WMMA GDN layer for M=128 batched prefill (BF16 WMMA dense + sorted MoE + 2-launch GDN)."""
    dev = DeviceRef.GPU()
    base_inputs: list[Any] = [
        TensorType(DType.bfloat16, (M, HC, H), dev),                 # 0: streams
        BufferType(DType.float32, (4, GDN_CONV_C), dev),             # 1: conv_state
        BufferType(DType.float32, (GDN_HV, GDN_D, GDN_D), dev),      # 2: ssm_state
        BufferType(DType.float32, (M, GDN_CONV_C), dev),             # 3: conv_scratch (4 MB shared!)
    ]
    off = len(base_inputs)
    weight_inputs: list[Any] = [
        # HC Attn (off+0..3)
        TensorType(DType.float32, (HC, H), dev),
        TensorType(DType.int8, (HC_LR + HC, HC_DIM), dev),
        TensorType(DType.bfloat16, (HC_LR + HC, HC_DIM // 32), dev),
        TensorType(DType.uint8, (HC_DIM, Q6K_LR_ALIGNED), dev),
        # GDN weights (off+4..12)
        TensorType(DType.uint8, (GDN_QKVZ, Q5K_H_BYTES), dev),
        TensorType(DType.int8, (GDN_HV * 2, H), dev),
        TensorType(DType.bfloat16, (GDN_HV * 2, H // 32), dev),
        TensorType(DType.float32, (GDN_HV,), dev),
        TensorType(DType.float32, (GDN_HV,), dev),
        TensorType(DType.float32, (GDN_CONV_C, 4), dev),
        TensorType(DType.float32, (GDN_D,), dev),
        TensorType(DType.int8, (H, GDN_Z_DIM), dev),
        TensorType(DType.bfloat16, (H, GDN_Z_DIM // 32), dev),
        # HC FFN (off+13..16)
        TensorType(DType.float32, (HC, H), dev),
        TensorType(DType.int8, (HC_LR + HC, HC_DIM), dev),
        TensorType(DType.bfloat16, (HC_LR + HC, HC_DIM // 32), dev),
        TensorType(DType.uint8, (HC_DIM, Q6K_LR_ALIGNED), dev),
        # Fused RSH + MoE + Shared-Down (off+17..24, no offs_const needed!)
        TensorType(DType.int8, (RSH_N, H), dev),
        TensorType(DType.bfloat16, (RSH_N, H // 32), dev),
        TensorType(DType.uint8, (E, MOE_INTER, IQ4_H_BYTES), dev),
        TensorType(DType.uint8, (E, MOE_INTER, IQ4_H_BYTES), dev),
        TensorType(DType.uint8, (E, H, Q4K_I_BYTES), dev),
        TensorType(DType.int8, (H, SH_INTER), dev),
        TensorType(DType.bfloat16, (H, SH_INTER // 32), dev),
        TensorType(DType.float32, (H,), dev),
    ]
    with Graph(f"qwen4_gdn_wmma_m{M}", input_types=base_inputs + weight_inputs, custom_extensions=[CUSTOM_OPS_DIR]) as g:
        inp = g.inputs
        streams, conv_st, ssm_st, conv_scratch = inp[0], inp[1], inp[2], inp[3]

        cur, attn_inj = _hc_mix_wmma_q6k(streams, inp[off], inp[off + 1], inp[off + 2], inp[off + 3], M=M)
        qkvz = _wmma_linear_q5k(cur, inp[off + 4], GDN_QKVZ)
        ba = fixed_point_linear(cur, inp[off + 5], inp[off + 6], GDN_HV * 2, bits=8, use_wmma_prefill=True)
        final_in = ops.inplace_custom(
            "qwen4_gdn_prefill_wy",
            device=dev,
            values=[conv_st, ssm_st, conv_scratch, qkvz, ba, inp[off + 9], inp[off + 7], inp[off + 8], inp[off + 10]],
            out_types=[TensorType(DType.bfloat16, (M, GDN_Z_DIM), dev)],
        )[0]
        attn_res = _wmma_linear_w8(final_in, inp[off + 11], inp[off + 12], H)
        streams = _hc_combine(streams, attn_res, attn_inj, M=M)

        cur_ffn, ffn_inj = _hc_mix_wmma_q6k(streams, inp[off + 13], inp[off + 14], inp[off + 15], inp[off + 16], M=M)
        streams = _moe_and_shared_ffn_hc_combine_sorted(
            streams, ffn_inj, cur_ffn,
            inp[off + 17], inp[off + 18], inp[off + 19], inp[off + 20], inp[off + 21],
            inp[off + 22], inp[off + 23], inp[off + 24], M=M,
        )
        g.output(streams)
    return g


def _build_attn_wmma_prefill_graph(M: int = 512) -> Graph:
    """Stage 8 Hybrid WMMA Full-Attention layer w/ QSA Sparse Indexer + Dynamic INT8 KV."""
    dev = DeviceRef.GPU()
    qsa_t = _qsa_state_types()
    n_qsa = len(qsa_t)
    base_inputs: list[Any] = [TensorType(DType.bfloat16, (M, HC, H), dev)] + qsa_t + [TensorType(DType.int32, ("p_len",), dev)]
    off = len(base_inputs)
    weight_inputs: list[Any] = [
        # HC Attn (0..3)
        TensorType(DType.float32, (HC, H), dev),
        TensorType(DType.int8, (HC_LR + HC, HC_DIM), dev),
        TensorType(DType.bfloat16, (HC_LR + HC, HC_DIM // 32), dev),
        TensorType(DType.uint8, (HC_DIM, Q6K_LR_ALIGNED), dev),
        # Full Attn (4..9)
        TensorType(DType.int8, (ATTN_QKV, H), dev),
        TensorType(DType.bfloat16, (ATTN_QKV, H // 32), dev),
        TensorType(DType.float32, (ATTN_D,), dev),
        TensorType(DType.float32, (ATTN_D,), dev),
        TensorType(DType.int8, (H, ATTN_HQ * ATTN_D), dev),
        TensorType(DType.bfloat16, (H, ATTN_HQ * ATTN_D // 32), dev),
        # QSA Indexer (10..13)
        TensorType(DType.int8, (IDX_QK, H), dev),
        TensorType(DType.bfloat16, (IDX_QK, H // 32), dev),
        TensorType(DType.float32, (IDX_DIM,), dev),
        TensorType(DType.float32, (IDX_DIM,), dev),
        # HC FFN (14..17)
        TensorType(DType.float32, (HC, H), dev),
        TensorType(DType.int8, (HC_LR + HC, HC_DIM), dev),
        TensorType(DType.bfloat16, (HC_LR + HC, HC_DIM // 32), dev),
        TensorType(DType.uint8, (HC_DIM, Q6K_LR_ALIGNED), dev),
        # Fused RSH + MoE + Shared-Down (18..25, no offs_const needed!)
        TensorType(DType.int8, (RSH_N, H), dev),
        TensorType(DType.bfloat16, (RSH_N, H // 32), dev),
        TensorType(DType.uint8, (E, MOE_INTER, IQ4_H_BYTES), dev),
        TensorType(DType.uint8, (E, MOE_INTER, IQ4_H_BYTES), dev),
        TensorType(DType.uint8, (E, H, Q4K_I_BYTES), dev),
        TensorType(DType.int8, (H, SH_INTER), dev),
        TensorType(DType.bfloat16, (H, SH_INTER // 32), dev),
        TensorType(DType.float32, (H,), dev),
    ]
    with Graph(f"qwen4_attn_wmma_m{M}", input_types=base_inputs + weight_inputs, custom_extensions=[CUSTOM_OPS_DIR]) as g:
        inp = list(g.inputs)
        streams = inp[0]
        qsa_bufs = inp[1 : 1 + n_qsa]
        pos_t = inp[1 + n_qsa]
        w = inp[off:]

        cur, attn_inj = _hc_mix_wmma_q6k(streams, w[0], w[1], w[2], w[3], M=M)
        qkv_all = _wmma_linear_w8(cur, w[4], w[5], ATTN_QKV)
        qk_idx = _wmma_linear_w8(cur, w[10], w[11], IDX_QK)
        gated_attn = ops.inplace_custom(
            "qwen4_qsa_sparse_attn",
            device=dev,
            values=[*qsa_bufs, qkv_all, qk_idx, w[6], w[7], w[12], w[13], pos_t],
            out_types=[TensorType(DType.bfloat16, (M, ATTN_HQ * ATTN_D), dev)],
        )[0]
        attn_res = _wmma_linear_w8(gated_attn, w[8], w[9], H)
        streams = _hc_combine(streams, attn_res, attn_inj, M=M)

        cur_ffn, ffn_inj = _hc_mix_wmma_q6k(streams, w[14], w[15], w[16], w[17], M=M)
        streams = _moe_and_shared_ffn_hc_combine_sorted(
            streams, ffn_inj, cur_ffn, w[18], w[19], w[20], w[21], w[22],
            w[23], w[24], w[25], M=M,
        )
        g.output(streams)
    return g


def _build_mtp_kv_prefill_graph(M: int, mrope: bool = False) -> Graph:
    """Fast batched Layer-40 MTP INT8 KV + QSA Indexer Pool fill for prefill!"""
    dev = DeviceRef.GPU()
    qsa_t = _qsa_state_types()
    n_qsa = len(qsa_t)
    base_inputs: list[Any] = [
        TensorType(DType.bfloat16, (M, H), dev),      # 0: tok_embd e
        TensorType(DType.bfloat16, (M, HC, H), dev),  # 1: h_prev
    ] + qsa_t + [
        TensorType(DType.int32, ("p_len",), dev),     # 2 + n_qsa: pos0
    ]
    if mrope:
        base_inputs.append(TensorType(DType.int32, (M, 3), dev))  # 3 + n_qsa: pos_thw
    off = len(base_inputs)
    weight_inputs: list[Any] = [
        # Only the 15 weights needed up through KV + QSA Indexer write (0..14):
        TensorType(DType.float32, (H,), dev),                         # 0: nextn.enorm
        TensorType(DType.float32, (HC_DIM,), dev),                    # 1: nextn.hnorm
        TensorType(DType.uint8, (H, Q5K_2H_BYTES), dev),              # 2: nextn.eh_proj Q5_K
        TensorType(DType.float32, (HC, H), dev),                      # 3: hc_attn_norm
        TensorType(DType.int8, (HC_LR + HC, HC_DIM), dev),            # 4: hc_attn_di_q
        TensorType(DType.bfloat16, (HC_LR + HC, HC_DIM // 32), dev),  # 5: hc_attn_di_s
        TensorType(DType.uint8, (HC_DIM, Q5K_LR_BYTES), dev),         # 6: hc_attn_up Q5_K
        TensorType(DType.int8, (ATTN_QKV, H), dev),                   # 7: attn_qkv_q
        TensorType(DType.bfloat16, (ATTN_QKV, H // 32), dev),         # 8: attn_qkv_s
        TensorType(DType.float32, (ATTN_D,), dev),                    # 9: attn_q_norm
        TensorType(DType.float32, (ATTN_D,), dev),                    # 10: attn_k_norm
        TensorType(DType.int8, (IDX_QK, H), dev),                     # 11: idx_qk_q
        TensorType(DType.bfloat16, (IDX_QK, H // 32), dev),           # 12: idx_qk_s
        TensorType(DType.float32, (IDX_DIM,), dev),                   # 13: idx_q_norm
        TensorType(DType.float32, (IDX_DIM,), dev),                   # 14: idx_k_norm
    ]
    gname = f"qwen4_mtp_kv_{'mrope_' if mrope else ''}m{M}"
    with Graph(gname, input_types=base_inputs + weight_inputs, custom_extensions=[CUSTOM_OPS_DIR]) as g:
        inp = list(g.inputs)
        e_emb, h_in = inp[0], inp[1]
        qsa_bufs = inp[2 : 2 + n_qsa]
        pos_t = inp[2 + n_qsa]
        pos_thw = inp[3 + n_qsa] if mrope else None
        w = inp[off:]
        eh_in = ops.custom(
            "qwen4_mtp_eh_norm_concat",
            device=dev,
            values=[e_emb, h_in, w[0], w[1]],
            out_types=[TensorType(DType.bfloat16, (M * HC, 2 * H), dev)],
        )[0]
        res_2d = _wmma_linear_q5k(eh_in, w[2], H)
        streams = ops.reshape(res_2d, (M, HC, H))
        cur, _ = _hc_mix_wmma_q5k(streams, w[3], w[4], w[5], w[6], M=M)
        qkv_all = _wmma_linear_w8(cur, w[7], w[8], ATTN_QKV)
        qk_idx = _wmma_linear_w8(cur, w[11], w[12], IDX_QK)
        if pos_thw is not None:
            gated_attn = ops.inplace_custom(
                "qwen4_qsa_sparse_attn_mrope",
                device=dev,
                values=[*qsa_bufs, qkv_all, qk_idx, w[9], w[10], w[13], w[14], pos_t, pos_thw],
                out_types=[TensorType(DType.bfloat16, (M, ATTN_HQ * ATTN_D), dev)],
            )[0]
        else:
            gated_attn = ops.inplace_custom(
                "qwen4_qsa_sparse_attn",
                device=dev,
                values=[*qsa_bufs, qkv_all, qk_idx, w[9], w[10], w[13], w[14], pos_t],
                out_types=[TensorType(DType.bfloat16, (M, ATTN_HQ * ATTN_D), dev)],
            )[0]
        g.output(gated_attn)
    return g


def _build_head_graph(M: int = 1) -> Graph:
    """Final HC-4 head mixer + Native Mojo Q6_K lm_head (reads 417 MB ONCE for M=3!)."""
    dev = DeviceRef.GPU()
    with Graph(
        f"qwen4_head_m{M}",
        input_types=[
            TensorType(DType.bfloat16, (M, HC, H), dev),
            TensorType(DType.float32, (HC, H), dev),
            TensorType(DType.int8, (HC_LR, HC_DIM), dev),
            TensorType(DType.bfloat16, (HC_LR, HC_DIM // 32), dev),
            TensorType(DType.int8, (HC_DIM, HC_LR), dev),
            TensorType(DType.bfloat16, (HC_DIM, HC_LR // 32), dev),
            TensorType(DType.uint8, (VOCAB, Q6K_H_BYTES), dev),
        ],
        custom_extensions=[CUSTOM_OPS_DIR],
    ) as g:
        inp = g.inputs
        xn = ops.custom(
            "qwen4_hc_rmsnorm",
            device=dev,
            values=[inp[0], inp[1]],
            out_types=[TensorType(DType.bfloat16, (M, HC_DIM), dev)],
        )[0]
        lo = ops.cast(fixed_point_linear(xn, inp[2], inp[3], HC_LR, bits=8), DType.float32) * 0.25
        gate = fixed_point_linear(ops.cast(ops.silu(lo), DType.bfloat16), inp[4], inp[5], HC_DIM, bits=8)
        cur = ops.custom(
            "qwen4_hc_gate_collapse",
            device=dev,
            values=[xn, gate],
            out_types=[TensorType(DType.bfloat16, (M, H), dev)],
        )[0]
        logits = ops.custom(
            "linear_q6_k",
            device=dev,
            values=[cur, inp[6]],
            out_types=[TensorType(DType.bfloat16, (M, VOCAB), dev)],
        )[0]
        g.output(ops.cast(logits, DType.float32))
    return g


def _build_mtp_graph(emit_logits: bool = True, mrope: bool = False) -> Graph:
    """Layer-40 MTP block w/ QSA Sparse Indexer + Dynamic INT8 KV (symbolic capacity!).

    emit_logits=True  : draft step -> returns (res_hc [1, 4, 2048], draft_logits [1, VOCAB])
    emit_logits=False : KV catch-up -> returns (res_hc [1, 4, 2048],) in ~0.45 ms (skips 1.86 ms lm_head!)
    """
    dev = DeviceRef.GPU()
    qsa_t = _qsa_state_types()
    n_qsa = len(qsa_t)
    base_inputs: list[Any] = [
        TensorType(DType.bfloat16, (1, H), dev),      # 0: tok_embd e_{p+1}
        TensorType(DType.bfloat16, (1, HC, H), dev),  # 1: h_p
    ] + qsa_t + [
        TensorType(DType.int32, ("p_len",), dev),     # 2 + n_qsa: pos
    ]
    if mrope:
        base_inputs.append(TensorType(DType.int32, (1, 3), dev))  # 3 + n_qsa: pos_thw
    off = len(base_inputs)
    weight_inputs: list[Any] = [
        # MTP input projection (0..2)
        TensorType(DType.float32, (H,), dev),                         # 0: nextn.enorm
        TensorType(DType.float32, (HC_DIM,), dev),                    # 1: nextn.hnorm
        TensorType(DType.uint8, (H, Q5K_2H_BYTES), dev),              # 2: nextn.eh_proj (Q5_K)
        # HC Attn (3..6) — hc_up is Q5_K!
        TensorType(DType.float32, (HC, H), dev),                      # 3: hc_attn_norm
        TensorType(DType.int8, (HC_LR + HC, HC_DIM), dev),            # 4: hc_attn_di_q
        TensorType(DType.bfloat16, (HC_LR + HC, HC_DIM // 32), dev),  # 5: hc_attn_di_s
        TensorType(DType.uint8, (HC_DIM, Q5K_LR_BYTES), dev),         # 6: hc_attn_up Q5_K
        # Full Attn (7..12)
        TensorType(DType.int8, (ATTN_QKV, H), dev),                   # 7: attn_qkv_q
        TensorType(DType.bfloat16, (ATTN_QKV, H // 32), dev),         # 8: attn_qkv_s
        TensorType(DType.float32, (ATTN_D,), dev),                    # 9: attn_q_norm
        TensorType(DType.float32, (ATTN_D,), dev),                    # 10: attn_k_norm
        TensorType(DType.int8, (H, ATTN_HQ * ATTN_D), dev),           # 11: attn_o_q
        TensorType(DType.bfloat16, (H, ATTN_HQ * ATTN_D // 32), dev), # 12: attn_o_s
        # QSA Indexer (13..16)
        TensorType(DType.int8, (IDX_QK, H), dev),                     # 13: idx_qk_q
        TensorType(DType.bfloat16, (IDX_QK, H // 32), dev),           # 14: idx_qk_s
        TensorType(DType.float32, (IDX_DIM,), dev),                   # 15: idx_q_norm
        TensorType(DType.float32, (IDX_DIM,), dev),                   # 16: idx_k_norm
        # HC FFN (17..20) — hc_up is Q5_K!
        TensorType(DType.float32, (HC, H), dev),                      # 17: hc_ffn_norm
        TensorType(DType.int8, (HC_LR + HC, HC_DIM), dev),            # 18: hc_ffn_di_q
        TensorType(DType.bfloat16, (HC_LR + HC, HC_DIM // 32), dev),  # 19: hc_ffn_di_s
        TensorType(DType.uint8, (HC_DIM, Q5K_LR_BYTES), dev),         # 20: hc_ffn_up Q5_K
        # Fused RSH + Q5_K MoE + Shared-Down (21..29)
        TensorType(DType.int8, (RSH_N, H), dev),                      # 21: rsh_q
        TensorType(DType.bfloat16, (RSH_N, H // 32), dev),            # 22: rsh_s
        TensorType(DType.uint8, (E, MOE_INTER, Q5K_H_BYTES), dev),    # 23: gate_exps Q5_K
        TensorType(DType.uint8, (E, MOE_INTER, Q5K_H_BYTES), dev),    # 24: up_exps Q5_K
        TensorType(DType.uint8, (E, H, Q5K_I_BYTES), dev),            # 25: down_exps Q5_K
        TensorType(DType.uint32, (TOP_K + 1,), dev),                  # 26: offs
        TensorType(DType.int8, (H, SH_INTER), dev),                   # 27: sh_d_q
        TensorType(DType.bfloat16, (H, SH_INTER // 32), dev),         # 28: sh_d_s
        TensorType(DType.float32, (H,), dev),                         # 29: sh_gate_w
    ]
    if emit_logits:
        weight_inputs.extend([
            TensorType(DType.float32, (HC, H), dev),                  # 30: nextn.hc_head_norm
            TensorType(DType.int8, (HC_LR, HC_DIM), dev),             # 31: nextn.hc_head_down_q
            TensorType(DType.bfloat16, (HC_LR, HC_DIM // 32), dev),   # 32: nextn.hc_head_down_s
            TensorType(DType.uint8, (HC_DIM, Q5K_LR_BYTES), dev),     # 33: nextn.hc_head_up Q5_K
            TensorType(DType.uint8, (VOCAB, Q6K_H_BYTES), dev),       # 34: shared lm_head Q6_K
        ])

    gname = f"qwen4_mtp_{'mrope_' if mrope else ''}{'draft' if emit_logits else 'kv'}"
    with Graph(gname, input_types=base_inputs + weight_inputs, custom_extensions=[CUSTOM_OPS_DIR]) as g:
        inp = list(g.inputs)
        e_emb, h_in = inp[0], inp[1]
        qsa_bufs = inp[2 : 2 + n_qsa]
        pos_t = inp[2 + n_qsa]
        pos_thw = inp[3 + n_qsa] if mrope else None
        w = inp[off:]

        # 1) [rms_norm_2048(e) ; rms_norm_8192(h)_c] -> eh_proj -> [1, 4, 2048]
        eh_in = ops.custom(
            "qwen4_mtp_eh_norm_concat",
            device=dev,
            values=[e_emb, h_in, w[0], w[1]],
            out_types=[TensorType(DType.bfloat16, (HC, 2 * H), dev)],
        )[0]
        res_2d = ops.custom(
            "linear_q5_k",
            device=dev,
            values=[eh_in, w[2]],
            out_types=[TensorType(DType.bfloat16, (HC, H), dev)],
        )[0]
        streams = ops.reshape(res_2d, (1, HC, H))

        # 2) QSA Sparse Full-Attention block
        cur, attn_inj = _hc_mix_q5k(streams, w[3], w[4], w[5], w[6])
        qkv_all = fixed_point_linear(cur, w[7], w[8], ATTN_QKV, bits=8)
        qk_idx = fixed_point_linear(cur, w[13], w[14], IDX_QK, bits=8)
        if pos_thw is not None:
            gated_attn = ops.inplace_custom(
                "qwen4_qsa_sparse_attn_mrope",
                device=dev,
                values=[*qsa_bufs, qkv_all, qk_idx, w[9], w[10], w[15], w[16], pos_t, pos_thw],
                out_types=[TensorType(DType.bfloat16, (1, ATTN_HQ * ATTN_D), dev)],
            )[0]
        else:
            gated_attn = ops.inplace_custom(
                "qwen4_qsa_sparse_attn",
                device=dev,
                values=[*qsa_bufs, qkv_all, qk_idx, w[9], w[10], w[15], w[16], pos_t],
                out_types=[TensorType(DType.bfloat16, (1, ATTN_HQ * ATTN_D), dev)],
            )[0]
        attn_res = fixed_point_linear(gated_attn, w[11], w[12], H, bits=8)
        streams = _hc_combine(streams, attn_res, attn_inj, M=1)

        # 3) MoE-256 (Q5_K) + Shared Expert block
        cur_ffn, ffn_inj = _hc_mix_q5k(streams, w[17], w[18], w[19], w[20])
        rsh = fixed_point_linear(cur_ffn, w[21], w[22], RSH_N, bits=8)
        top_vals, ids_i32, sh_gate, sh_mid = ops.custom(
            "qwen4_router_topk8_shgate",
            device=dev,
            values=[rsh, cur_ffn, w[29]],
            out_types=[
                TensorType(DType.float32, (TOP_K,), dev),
                TensorType(DType.int32, (TOP_K,), dev),
                TensorType(DType.float32, (1,), dev),
                TensorType(DType.bfloat16, (1, SH_INTER), dev),
            ],
        )
        mid = ops.custom(
            "grouped_matmul_q5_k_swiglu",
            device=dev,
            values=[cur_ffn, w[23], w[24], w[26], ids_i32],
            out_types=[TensorType(DType.bfloat16, (TOP_K, MOE_INTER), dev)],
        )[0]
        exp_out = ops.custom(
            "grouped_matmul_q5_k",
            device=dev,
            values=[mid, w[25], w[26], ids_i32],
            out_types=[TensorType(DType.bfloat16, (TOP_K, H), dev)],
        )[0]
        sh_out = fixed_point_linear(sh_mid, w[27], w[28], H, bits=8)
        streams = ops.custom(
            "qwen4_moe_sh_hc_combine",
            device=dev,
            values=[streams, exp_out, top_vals, sh_out, sh_gate, ffn_inj],
            out_types=[TensorType(DType.bfloat16, (1, HC, H), dev)],
        )[0]

        if not emit_logits:
            g.output(streams)
            return g

        # 4) MTP head mixer + shared Q6_K lm_head
        xn_h = ops.custom(
            "qwen4_hc_rmsnorm",
            device=dev,
            values=[streams, w[30]],
            out_types=[TensorType(DType.bfloat16, (1, HC_DIM), dev)],
        )[0]
        lo_h = ops.cast(fixed_point_linear(xn_h, w[31], w[32], HC_LR, bits=8), DType.float32) * 0.25
        gate_h = ops.custom(
            "linear_q5_k",
            device=dev,
            values=[ops.cast(ops.silu(lo_h), DType.bfloat16), w[33]],
            out_types=[TensorType(DType.bfloat16, (1, HC_DIM), dev)],
        )[0]
        cur_h = ops.custom(
            "qwen4_hc_gate_collapse",
            device=dev,
            values=[xn_h, gate_h],
            out_types=[TensorType(DType.bfloat16, (1, H), dev)],
        )[0]
        logits = ops.custom(
            "linear_q6_k",
            device=dev,
            values=[cur_h, w[34]],
            out_types=[TensorType(DType.bfloat16, (1, VOCAB), dev)],
        )[0]
        g.output(streams, ops.cast(logits, DType.float32))
    return g


def compute_mrope_positions(
    token_ids: list[int],
    image_grids: list[tuple[int, int, int]],
    image_pad_id: int = IMAGE_PAD_ID,
    start_pos: int = 0,
) -> tuple[np.ndarray, int]:
    """Build Qwen4/Qwen3-VL IMRoPE 3D positions (T, H, W) [N, 3] and final pos_delta."""
    n = len(token_ids)
    pos_thw = np.empty((n, 3), dtype=np.int32)
    p = int(start_pos)
    img_idx = 0
    i = 0
    while i < n:
        if token_ids[i] == image_pad_id:
            if img_idx >= len(image_grids):
                raise ValueError(f"More <|image_pad|> spans than image_grids ({len(image_grids)})")
            _pt, ph, pw = image_grids[img_idx]
            img_idx += 1
            expected = ph * pw
            span_start = i
            while i < n and token_ids[i] == image_pad_id:
                i += 1
            span_len = i - span_start
            if span_len != expected:
                raise ValueError(f"Image span {img_idx - 1} length {span_len} != expected {ph}*{pw}={expected}")
            for k in range(span_len):
                pos_thw[span_start + k, 0] = p
                pos_thw[span_start + k, 1] = p + (k // pw)
                pos_thw[span_start + k, 2] = p + (k % pw)
            p += max(ph, pw)
        else:
            pos_thw[i, 0] = p
            pos_thw[i, 1] = p
            pos_thw[i, 2] = p
            p += 1
            i += 1
    if img_idx != len(image_grids):
        raise ValueError(f"Expected {len(image_grids)} image spans, found {img_idx}")
    pos_delta = p - (int(start_pos) + n)
    return pos_thw, pos_delta


def _compute_mef_fingerprint(
    dev: Any,
    enable_mtp: bool,
    enable_m4: bool,
    prefill_chunk: int,
    prefill_wmma_chunk: int,
    has_vision: bool = False,
    prefill_wmma_mid_chunk: int = 128,
) -> str:
    h = hashlib.sha256()
    max_ver = str(getattr(max_engine, "__version__", "unknown"))
    dev_sig = f"{dev!r}|{getattr(dev, 'label', '')}|{getattr(dev, 'architecture_name', '')}"
    h.update(
        f"{max_ver}|{dev_sig}|mtp={enable_mtp}|m4={enable_m4}|mp={prefill_chunk}|"
        f"wmma={prefill_wmma_chunk}|wmma_mid={prefill_wmma_mid_chunk}|vis={has_vision}|".encode()
    )
    for fp in sorted(CUSTOM_OPS_DIR.glob("*.mojo")):
        h.update(fp.name.encode())
        h.update(fp.read_bytes())
    # Hash only graph/op definitions above _compute_mef_fingerprint so runtime-only updates keep MEFs warm.
    graph_prefix = Path(__file__).read_text(encoding="utf-8").split("def _compute_mef_fingerprint", 1)[0]
    h.update(graph_prefix.encode("utf-8"))
    if has_vision:
        vp = Path(__file__).with_name("vision.py")
        if vp.is_file():
            h.update(vp.read_bytes())
    return h.hexdigest()[:16]


@dataclass
class SlotState:
    slot_id: int
    kv_cap: int = 0
    pool_cap: int = 0
    qsa_caches: dict[int, dict[str, Buffer]] = field(default_factory=dict)
    mtp_qsa_cache: dict[str, Buffer] | None = None
    gdn_conv_states: dict[int, Buffer] = field(default_factory=dict)
    gdn_ssm_states: dict[int, Buffer] = field(default_factory=dict)
    ple_conv_hist: Buffer | None = None
    pos: int = 0
    pos_delta: int = 0
    mtp_pos: int = 0
    mtp_pending_h: Buffer | None = None
    history_tokens: list[int] = field(default_factory=list)
    image_hashes: list[str] = field(default_factory=list)
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    in_use: bool = False
    last_used: float = 0.0
    has_images: bool = False


def _count_image_spans(token_ids: list[int], end: int, image_pad_id: int = IMAGE_PAD_ID) -> int | None:
    """Count complete <|image_pad|> spans in token_ids[:end]; return None if `end` splits a span."""
    if end <= 0:
        return 0
    n = len(token_ids)
    if end < n and token_ids[end - 1] == image_pad_id and token_ids[end] == image_pad_id:
        return None
    count = 0
    in_span = False
    for i in range(min(end, n)):
        if token_ids[i] == image_pad_id:
            if not in_span:
                count += 1
                in_span = True
        else:
            in_span = False
    return count


def select_slot_candidate(
    slots: list[Any],
    prompt_ids: list[int] | None = None,
    has_images: bool = False,
    image_hashes: list[str] | None = None,
) -> tuple[int, int]:
    """Choose best idle slot via longest matching prefix (text or multimodal) or LRU eviction -> (slot_id, matched_len)."""
    idle = [s for s in slots if not s.in_use]
    if not idle:
        raise RuntimeError("No idle slots available")

    if prompt_ids:
        best_slot = None
        best_len = 0
        n_prompt = len(prompt_ids)
        img_hashes = list(image_hashes or [])

        def _candidate_matches(cand_tokens: list[int], cand_hashes: list[str]) -> int:
            n_cand = len(cand_tokens)
            if not (0 < n_cand < n_prompt) or prompt_ids[:n_cand] != cand_tokens:
                return 0
            n_imgs = _count_image_spans(prompt_ids, n_cand)
            if n_imgs is None:
                return 0
            if n_imgs > 0:
                if not has_images or len(cand_hashes) < n_imgs or cand_hashes[:n_imgs] != img_hashes[:n_imgs]:
                    return 0
            elif cand_hashes:
                return 0
            return n_cand

        for s in idle:
            if s.kv_cap == 0:
                continue
            s_hashes = getattr(s, "image_hashes", [])
            cand_best = _candidate_matches(s.history_tokens, s_hashes)
            for cp in s.checkpoints:
                cand_best = max(cand_best, _candidate_matches(cp["tokens"], cp.get("image_hashes", [])))
            if cand_best > best_len or (
                cand_best > 0 and cand_best == best_len and best_slot is not None and s.last_used > best_slot.last_used
            ):
                best_len = cand_best
                best_slot = s
        if best_slot is not None and best_len > 0:
            return best_slot.slot_id, best_len

    lru = min(idle, key=lambda s: (s.last_used, s.slot_id))
    return lru.slot_id, 0


class Qwen4MAXDecoder:
    """Live 40-layer + Layer-40 MTP Qwen4-35B-A3B engine on MAX 27.1 + Mojo 1.4 (512K-1M Long Context!)."""

    def __init__(
        self,
        shard_paths: list[str | Path],
        max_seq: int = 524_288,
        warm_ple: bool = True,
        enable_mtp: bool = True,
        initial_kv_cap: int = INITIAL_KV_CAP,
        enable_m4: bool = False,
        max_checkpoints: int = 6,
        mef_cache_dir: str | Path | None = None,
        warm_ple_async: bool = False,
        mmproj_path: str | Path | None = None,
        num_slots: int = 1,
        prefill_wmma_mid_chunk: int = 128,
    ):
        self.dev = Accelerator()
        self.cpu_dev = Buffer.from_numpy(np.zeros(1, dtype=np.uint8)).device
        self.prefill_chunk = 16
        self.prefill_wmma_mid_chunk = int(prefill_wmma_mid_chunk)
        self.prefill_wmma_chunk = 512
        self.max_seq = max(64, ((int(max_seq) + 63) // 64) * 64)
        self.initial_kv_cap = min(self.max_seq, max(256, ((int(initial_kv_cap) + 63) // 64) * 64))
        self.num_slots = max(1, int(num_slots))
        self.slots: list[SlotState] = [SlotState(slot_id=i) for i in range(self.num_slots)]
        self._bound_slot_id: int = -1
        self.kv_cap = 0
        self.pool_cap = 0
        self.pos = 0
        self.pos_delta = 0
        self.mtp_pos = 0
        self.qsa_caches: dict[int, dict[str, Buffer]] = {}
        self.mtp_qsa_cache: dict[str, Buffer] = {}
        self.gdn_conv_states: dict[int, Buffer] = {}
        self.gdn_ssm_states: dict[int, Buffer] = {}
        self.history_tokens: list[int] = []
        self.enable_mtp = enable_mtp
        self.enable_m4 = enable_m4
        self.max_checkpoints = max_checkpoints
        self._checkpoints: list[dict[str, Any]] = []
        self.mef_cache_hit = False
        self.mmproj_path = str(mmproj_path) if mmproj_path else None
        self.has_vision = self.mmproj_path is not None
        self.vision: Qwen4VisionEncoder | None = None

        t0 = time.perf_counter()
        print(
            f"[Qwen4MAX] Opening GGUF shards on {self.dev} "
            f"(max_seq={self.max_seq:,}, init_kv_cap={self.initial_kv_cap:,}, free={self.dev.stats['free_memory']/1e9:.1f} GB)...",
            flush=True,
        )
        self.loader = Qwen4GGUFLoader(shard_paths)
        if enable_mtp and f"blk.{MTP_LAYER}.nextn.eh_proj.weight" not in self.loader.tensors:
            print("[Qwen4MAX] Warning: blk.40 MTP weights not found; disabling MTP.", flush=True)
            self.enable_mtp = False

        def _compile_all(sess: InferenceSession) -> None:
            # M=1 single-token decode graphs + fused 4-layer super-block (4x fewer host calls!)
            self.ple_model = sess.load(_build_ple_graph(M=1))
            self.gdn_model = sess.load(_build_gdn_layer_graph(M=1, verify_snapshots=False))
            self.attn_model = sess.load(_build_attn_layer_graph(M=1))
            self.super_m1_model = sess.load(_build_superblock_graph(M=1, verify_snapshots=False))
            self.head_model = sess.load(_build_head_graph(M=1))

            # M=16 chunked batched prompt prefill graphs (medium tail)
            self.ple_mp_model = sess.load(_build_ple_graph(M=self.prefill_chunk))
            self.gdn_mp_model = sess.load(_build_gdn_layer_graph(M=self.prefill_chunk, verify_snapshots=False))
            self.attn_mp_model = sess.load(_build_attn_layer_graph(M=self.prefill_chunk))

            # Stage 7/8 + Mid-tier: M=512 & M=128 Fused Dequant-WMMA + WY-GDN + QSA Sparse prefill graphs!
            self.ple_wmma_model = sess.load(_build_ple_graph(M=self.prefill_wmma_chunk))
            self.gdn_wmma_model = sess.load(_build_gdn_wmma_prefill_graph(M=self.prefill_wmma_chunk))
            self.attn_wmma_model = sess.load(_build_attn_wmma_prefill_graph(M=self.prefill_wmma_chunk))
            self._gdn_conv_scratch = Buffer.from_numpy(
                np.zeros((self.prefill_wmma_chunk, GDN_CONV_C), dtype=np.float32)
            ).to(self.dev)

            self.ple_wmma_mid_model = sess.load(_build_ple_graph(M=self.prefill_wmma_mid_chunk))
            self.gdn_wmma_mid_model = sess.load(_build_gdn_wmma_prefill_graph(M=self.prefill_wmma_mid_chunk))
            self.attn_wmma_mid_model = sess.load(_build_attn_wmma_prefill_graph(M=self.prefill_wmma_mid_chunk))
            self._gdn_conv_scratch_mid = Buffer.from_numpy(
                np.zeros((self.prefill_wmma_mid_chunk, GDN_CONV_C), dtype=np.float32)
            ).to(self.dev)

            # Tiny GPU-to-GPU prefix copy graphs for zero-recompile dynamic paged KV growth!
            self._cp_i8_3d = sess.load(_build_copy_prefix_graph("qwen4_copy_prefix_i8", DType.int8, 3, "qwen4_cp_i8_3d"))
            self._cp_i8_2d = sess.load(_build_copy_prefix_graph("qwen4_copy_prefix_i8", DType.int8, 2, "qwen4_cp_i8_2d"))
            self._cp_bf16_3d = sess.load(_build_copy_prefix_graph("qwen4_copy_prefix_bf16", DType.bfloat16, 3, "qwen4_cp_bf16_3d"))
            self._cp_bf16_2d = sess.load(_build_copy_prefix_graph("qwen4_copy_prefix_bf16", DType.bfloat16, 2, "qwen4_cp_bf16_2d"))

            # M=3 (k_draft=2, default) & optional M=4 (k_draft=3) MTP verify + Layer-40 MTP graphs
            if self.enable_mtp:
                self.ple_m3_model = sess.load(_build_ple_graph(M=3))
                self.gdn_m3_model = sess.load(_build_gdn_layer_graph(M=3, verify_snapshots=True))
                self.attn_m3_model = sess.load(_build_attn_layer_graph(M=3))
                self.super_m3_model = sess.load(_build_superblock_graph(M=3, verify_snapshots=True))
                self.head_m3_model = sess.load(_build_head_graph(M=3))

                if self.enable_m4:
                    self.ple_m4_model = sess.load(_build_ple_graph(M=4))
                    self.gdn_m4_model = sess.load(_build_gdn_layer_graph(M=4, verify_snapshots=True))
                    self.attn_m4_model = sess.load(_build_attn_layer_graph(M=4))
                    self.super_m4_model = sess.load(_build_superblock_graph(M=4, verify_snapshots=True))
                    self.head_m4_model = sess.load(_build_head_graph(M=4))

                self.mtp_draft_model = sess.load(_build_mtp_graph(emit_logits=True))
                self.mtp_kv_model = sess.load(_build_mtp_graph(emit_logits=False))
                self.mtp_kv_m16_model = sess.load(_build_mtp_kv_prefill_graph(M=self.prefill_chunk))
                self.mtp_kv_mid_model = sess.load(_build_mtp_kv_prefill_graph(M=self.prefill_wmma_mid_chunk))
                self.mtp_kv_m128_model = sess.load(_build_mtp_kv_prefill_graph(M=self.prefill_wmma_chunk))

            if self.has_vision:
                assert self.mmproj_path is not None
                self.attn_mrope_m1_model = sess.load(_build_attn_layer_graph(M=1, mrope=True))
                self.attn_mrope_mp_model = sess.load(_build_attn_layer_graph(M=self.prefill_chunk, mrope=True))
                if self.enable_mtp:
                    self.mtp_kv_mrope_m1_model = sess.load(_build_mtp_graph(emit_logits=False, mrope=True))
                    self.mtp_kv_mrope_m16_model = sess.load(_build_mtp_kv_prefill_graph(M=self.prefill_chunk, mrope=True))
                self.vision = Qwen4VisionEncoder(self.mmproj_path, self.dev, sess)

        tc = time.perf_counter()
        if mef_cache_dir is not None and str(mef_cache_dir).strip():
            root_dir = Path(mef_cache_dir).expanduser().resolve()
            fp = _compute_mef_fingerprint(
                self.dev, self.enable_mtp, self.enable_m4, self.prefill_chunk, self.prefill_wmma_chunk,
                has_vision=self.has_vision, prefill_wmma_mid_chunk=self.prefill_wmma_mid_chunk,
            )
            cache_dir = root_dir / fp
            manifest = cache_dir / "manifest.json"
            if manifest.is_file():
                print(f"[Qwen4MAX] Loading precompiled MEFs from {cache_dir} (MTP={self.enable_mtp})...", flush=True)
                try:
                    self.sess = InferenceSession(devices=[self.dev], precompiled_mefs=cache_dir)
                    _compile_all(self.sess)
                    self.mef_cache_hit = True
                except Exception as exc:
                    print(f"[Qwen4MAX] Warning: MEF cache load failed ({exc}); recompiling & refreshing cache...", flush=True)
                    shutil.rmtree(cache_dir, ignore_errors=True)
            if not self.mef_cache_hit:
                tmp_dir = root_dir / f".tmp-{fp}-{os.getpid()}"
                shutil.rmtree(tmp_dir, ignore_errors=True)
                tmp_dir.mkdir(parents=True, exist_ok=True)
                print(f"[Qwen4MAX] Compiling & exporting MEFs to {cache_dir} (MTP={self.enable_mtp})...", flush=True)
                try:
                    self.sess = InferenceSession(devices=[self.dev], export_mefs=tmp_dir)
                    _compile_all(self.sess)
                    shutil.rmtree(cache_dir, ignore_errors=True)
                    tmp_dir.replace(cache_dir)
                except Exception:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    raise
        else:
            print(f"[Qwen4MAX] Compiling symbolic-capacity MAX + Mojo graphs (MTP={self.enable_mtp})...", flush=True)
            self.sess = InferenceSession(devices=[self.dev])
            _compile_all(self.sess)

        self.graph_compile_s = time.perf_counter() - tc
        print(f"[Qwen4MAX] Graphs {'reloaded' if self.mef_cache_hit else 'compiled'} in {self.graph_compile_s:.2f}s!", flush=True)

        # Zero RoPE tables! Lightweight position scalar cache (4 bytes each, grows on demand).
        self._pos_cache: dict[int, Buffer] = {
            p: Buffer.from_numpy(np.array([p], dtype=np.int32)).to(self.dev) for p in range(4096)
        }
        self._pos2_cache: dict[tuple[int, int], Buffer] = {}
        self._offs_m1 = Buffer.from_numpy(np.arange(TOP_K + 1, dtype=np.uint32)).to(self.dev)
        self._offs_m3 = Buffer.from_numpy(np.arange(3 * TOP_K + 1, dtype=np.uint32)).to(self.dev)
        self._offs_m4 = Buffer.from_numpy(np.arange(4 * TOP_K + 1, dtype=np.uint32)).to(self.dev)
        self._offs_mp = Buffer.from_numpy(np.arange(self.prefill_chunk * TOP_K + 1, dtype=np.uint32)).to(self.dev)
        self._zero_streams = self._to_bf16(np.zeros((1, HC, H), dtype=np.float32))

        tw = time.perf_counter()
        self._load_all_weights()
        if self.enable_mtp:
            self._load_mtp_weights()
        print(f"[Qwen4MAX] All weights loaded in {time.perf_counter()-tw:.2f}s (free_mem={self.dev.stats['free_memory']/1e9:.1f} GB)!", flush=True)
        self._init_shared_scratch()
        self.image_hashes: list[str] = []
        self.bind_slot(0)
        # Warm PLE OS page cache AFTER GPU GTT allocations so amdgpu ttm does not evict it!
        if warm_ple:
            if warm_ple_async:
                import threading
                threading.Thread(target=self.loader.warm_ple_cache, daemon=True, name="warm-ple").start()
            else:
                self.loader.warm_ple_cache()
        print(
            f"[Qwen4MAX] Ready! Total startup {time.perf_counter()-t0:.2f}s "
            f"(slots={self.num_slots}, kv_cap={self.kv_cap:,}, free_mem={self.dev.stats['free_memory']/1e9:.1f} GB).",
            flush=True,
        )

    def _pos_buf(self, p: int, delta: int | None = None) -> Buffer:
        if delta is None:
            delta = self.pos_delta
        if delta == 0:
            b = self._pos_cache.get(p)
            if b is None:
                b = Buffer.from_numpy(np.array([p], dtype=np.int32)).to(self.dev)
                if len(self._pos_cache) < 16384:
                    self._pos_cache[p] = b
            return b
        key = (p, int(delta))
        b = self._pos2_cache.get(key)
        if b is None:
            b = Buffer.from_numpy(np.array([p, int(delta)], dtype=np.int32)).to(self.dev)
            if len(self._pos2_cache) < 8192:
                self._pos2_cache[key] = b
        return b

    def _to_bf16(self, arr_f32: np.ndarray) -> Buffer:
        u16 = f32_to_bf16_u16(arr_f32)
        return Buffer.from_dlpack(u16).view(DType.bfloat16, arr_f32.shape).to(self.dev)

    def _to_w8(self, q_i8: np.ndarray, s_u16: np.ndarray) -> tuple[Buffer, Buffer]:
        return (
            Buffer.from_numpy(q_i8).to(self.dev),
            Buffer.from_dlpack(s_u16).view(DType.bfloat16, s_u16.shape).to(self.dev),
        )

    def _pad_q6k_lr(self, raw: np.ndarray) -> np.ndarray:
        out = np.zeros((HC_DIM, Q6K_LR_ALIGNED), dtype=np.uint8)
        out[:, :Q6K_LR_BYTES] = raw.reshape(HC_DIM, Q6K_LR_BYTES)
        return out

    def _load_layer_cpu(self, il: int) -> dict[str, Any]:
        ldr = self.loader
        p = f"blk.{il}"
        d: dict[str, Any] = {"il": il, "is_attn": il in FULL_ATTN_LAYERS}
        d["hc_attn_norm"] = ldr.get_f32(f"{p}.hc_attn_norm.weight").reshape(HC, H)
        d["hc_attn_di"] = ldr.get_w8a16(f"{p}.hc_attn_down_inject.weight")
        d["hc_attn_up"] = self._pad_q6k_lr(ldr.tensors[f"{p}.hc_attn_up.weight"].data)
        d["hc_ffn_norm"] = ldr.get_f32(f"{p}.hc_ffn_norm.weight").reshape(HC, H)
        d["hc_ffn_di"] = ldr.get_w8a16(f"{p}.hc_ffn_down_inject.weight")
        d["hc_ffn_up"] = self._pad_q6k_lr(ldr.tensors[f"{p}.hc_ffn_up.weight"].data)

        if il in FULL_ATTN_LAYERS:
            aq_q, aq_s = ldr.get_w8a16(f"{p}.attn_q.weight")
            ak_q, ak_s = ldr.get_w8a16(f"{p}.attn_k.weight")
            av_q, av_s = ldr.get_w8a16(f"{p}.attn_v.weight")
            d["attn_qkv"] = (
                np.ascontiguousarray(np.concatenate([aq_q, ak_q, av_q], axis=0)),
                np.ascontiguousarray(np.concatenate([aq_s, ak_s, av_s], axis=0)),
            )
            d["attn_q_norm"] = ldr.get_f32(f"{p}.attn_q_norm.weight")
            d["attn_k_norm"] = ldr.get_f32(f"{p}.attn_k_norm.weight")
            d["attn_o"] = ldr.get_w8a16(f"{p}.attn_output.weight")
            # Stage 8 QSA Indexer projections fused into ONE [640, 2048] W8A16 matrix!
            iq_q, iq_s = ldr.get_w8a16(f"{p}.indexer.q_proj.weight")
            ik_q, ik_s = ldr.get_w8a16(f"{p}.indexer.k_proj.weight")
            d["idx_qk"] = (
                np.ascontiguousarray(np.concatenate([iq_q, ik_q], axis=0)),
                np.ascontiguousarray(np.concatenate([iq_s, ik_s], axis=0)),
            )
            d["idx_q_norm"] = ldr.get_f32(f"{p}.indexer.q_norm.weight")
            d["idx_k_norm"] = ldr.get_f32(f"{p}.indexer.k_norm.weight")
        else:
            d["qkvz"] = np.ascontiguousarray(ldr.tensors[f"{p}.attn_qkv_gate.weight"].data.reshape(GDN_QKVZ, Q5K_H_BYTES))
            d["ba"] = ldr.get_w8a16(f"{p}.ssm_beta_alpha.weight")
            d["ssm_a"] = ldr.get_f32(f"{p}.ssm_a")
            d["ssm_dt"] = ldr.get_f32(f"{p}.ssm_dt.bias")
            d["ssm_conv1d"] = ldr.get_f32(f"{p}.ssm_conv1d.weight")
            d["ssm_norm"] = ldr.get_f32(f"{p}.ssm_norm.weight")
            d["ssm_out"] = ldr.get_w8a16(f"{p}.ssm_out.weight")

        rt_q, rt_s = ldr.get_w8a16(f"{p}.ffn_gate_inp.weight")
        sg_q, sg_s = ldr.get_w8a16(f"{p}.ffn_gate_shexp.weight")
        su_q, su_s = ldr.get_w8a16(f"{p}.ffn_up_shexp.weight")
        d["rsh"] = (
            np.ascontiguousarray(np.concatenate([rt_q, sg_q, su_q], axis=0)),
            np.ascontiguousarray(np.concatenate([rt_s, sg_s, su_s], axis=0)),
        )
        d["gate_exps"] = np.ascontiguousarray(ldr.tensors[f"{p}.ffn_gate_exps.weight"].data.reshape(E, MOE_INTER, IQ4_H_BYTES))
        d["up_exps"] = np.ascontiguousarray(ldr.tensors[f"{p}.ffn_up_exps.weight"].data.reshape(E, MOE_INTER, IQ4_H_BYTES))
        d["down_exps"] = np.ascontiguousarray(ldr.tensors[f"{p}.ffn_down_exps.weight"].data.reshape(E, H, Q4K_I_BYTES))
        d["sh_d"] = ldr.get_w8a16(f"{p}.ffn_down_shexp.weight")
        d["sh_gate"] = ldr.get_f32(f"{p}.ffn_gate_inp_shexp.weight")
        return d

    def _load_all_weights(self) -> None:
        ldr = self.loader
        pk_q, pk_s = self._to_w8(*ldr.get_w8a16("blk.1.ple_key.weight"))
        pv_q, pv_s = self._to_w8(*ldr.get_w8a16("blk.1.ple_value.weight"))
        self.ple_weights = [
            pk_q, pk_s, pv_q, pv_s,
            Buffer.from_numpy(ldr.get_f32("blk.1.ple_norm_key.weight").reshape(HC, H)).to(self.dev),
            Buffer.from_numpy(ldr.get_f32("blk.1.ple_norm_query.weight").reshape(HC, H)).to(self.dev),
            Buffer.from_numpy(ldr.get_f32("blk.1.ple_norm_conv.weight").reshape(HC, H)).to(self.dev),
            Buffer.from_numpy(ldr.get_f32("blk.1.ple_conv1d.weight")).to(self.dev),
        ]

        hd_q, hd_s = self._to_w8(*ldr.get_w8a16("output_hc_down.weight"))
        hu_q, hu_s = self._to_w8(*ldr.get_w8a16("output_hc_up.weight"))
        self.lm_head_q6k = Buffer.from_numpy(
            np.ascontiguousarray(ldr.tensors["output.weight"].data.reshape(VOCAB, Q6K_H_BYTES))
        ).to(self.dev)
        self.head_weights = [
            Buffer.from_numpy(ldr.get_f32("output_hc_norm.weight").reshape(HC, H)).to(self.dev),
            hd_q, hd_s, hu_q, hu_s,
            self.lm_head_q6k,
        ]

        self.layer_weights: list[list[Buffer]] = [None] * N_LAYERS  # type: ignore
        self.layer_weights_m3: list[list[Buffer]] = [None] * N_LAYERS  # type: ignore
        self.layer_weights_m4: list[list[Buffer]] = [None] * N_LAYERS  # type: ignore
        self.layer_weights_mp: list[list[Buffer]] = [None] * N_LAYERS  # type: ignore
        self.layer_weights_wmma: list[list[Buffer]] = [None] * N_LAYERS  # type: ignore
        with ThreadPoolExecutor(max_workers=4) as pool:
            for idx_done, d in enumerate(pool.map(self._load_layer_cpu, range(N_LAYERS)), 1):
                il = d["il"]
                ha_di_q, ha_di_s = self._to_w8(*d["hc_attn_di"])
                hf_di_q, hf_di_s = self._to_w8(*d["hc_ffn_di"])
                rsh_q, rsh_s = self._to_w8(*d["rsh"])
                sh_d_q, sh_d_s = self._to_w8(*d["sh_d"])

                hc_ffn_norm = Buffer.from_numpy(d["hc_ffn_norm"]).to(self.dev)
                hc_ffn_up = Buffer.from_numpy(d["hc_ffn_up"]).to(self.dev)
                gate_exps = Buffer.from_numpy(d["gate_exps"]).to(self.dev)
                up_exps = Buffer.from_numpy(d["up_exps"]).to(self.dev)
                down_exps = Buffer.from_numpy(d["down_exps"]).to(self.dev)
                sh_gate = Buffer.from_numpy(d["sh_gate"]).to(self.dev)

                def _tail(offs_buf: Buffer) -> list[Buffer]:
                    return [
                        hc_ffn_norm, hf_di_q, hf_di_s, hc_ffn_up,
                        rsh_q, rsh_s, gate_exps, up_exps, down_exps,
                        offs_buf, sh_d_q, sh_d_s, sh_gate,
                    ]

                tail_wmma = [
                    hc_ffn_norm, hf_di_q, hf_di_s, hc_ffn_up,
                    rsh_q, rsh_s, gate_exps, up_exps, down_exps,
                    sh_d_q, sh_d_s, sh_gate,
                ]

                if d["is_attn"]:
                    aqkv_q, aqkv_s = self._to_w8(*d["attn_qkv"])
                    ao_q, ao_s = self._to_w8(*d["attn_o"])
                    iqk_q, iqk_s = self._to_w8(*d["idx_qk"])
                    head_part = [
                        Buffer.from_numpy(d["hc_attn_norm"]).to(self.dev),
                        ha_di_q, ha_di_s,
                        Buffer.from_numpy(d["hc_attn_up"]).to(self.dev),
                        aqkv_q, aqkv_s,
                        Buffer.from_numpy(d["attn_q_norm"]).to(self.dev),
                        Buffer.from_numpy(d["attn_k_norm"]).to(self.dev),
                        ao_q, ao_s,
                        iqk_q, iqk_s,
                        Buffer.from_numpy(d["idx_q_norm"]).to(self.dev),
                        Buffer.from_numpy(d["idx_k_norm"]).to(self.dev),
                    ]
                else:
                    ba_q, ba_s = self._to_w8(*d["ba"])
                    so_q, so_s = self._to_w8(*d["ssm_out"])
                    head_part = [
                        Buffer.from_numpy(d["hc_attn_norm"]).to(self.dev),
                        ha_di_q, ha_di_s,
                        Buffer.from_numpy(d["hc_attn_up"]).to(self.dev),
                        Buffer.from_numpy(d["qkvz"]).to(self.dev),
                        ba_q, ba_s,
                        Buffer.from_numpy(d["ssm_a"]).to(self.dev),
                        Buffer.from_numpy(d["ssm_dt"]).to(self.dev),
                        Buffer.from_numpy(d["ssm_conv1d"]).to(self.dev),
                        Buffer.from_numpy(d["ssm_norm"]).to(self.dev),
                        so_q, so_s,
                    ]
                self.layer_weights[il] = head_part + _tail(self._offs_m1)
                self.layer_weights_m3[il] = head_part + _tail(self._offs_m3)
                self.layer_weights_m4[il] = head_part + _tail(self._offs_m4)
                self.layer_weights_mp[il] = head_part + _tail(self._offs_mp)
                self.layer_weights_wmma[il] = head_part + tail_wmma
                d.clear()
                if idx_done % 10 == 0:
                    print(f"[Qwen4MAX] Loaded {idx_done}/{N_LAYERS} layers (free_mem={self.dev.stats['free_memory']/1e9:.1f} GB)...", flush=True)

        # Pre-flatten 4-layer super-block weight tuples for blocks 1..9 (layers 4..39)
        self.super_weights_m1: dict[int, list[Buffer]] = {}
        self.super_weights_m3: dict[int, list[Buffer]] = {}
        self.super_weights_m4: dict[int, list[Buffer]] = {}
        for blk in range(1, N_LAYERS // 4):
            b0 = blk * 4
            self.super_weights_m1[blk] = (
                self.layer_weights[b0] + self.layer_weights[b0 + 1] + self.layer_weights[b0 + 2] + self.layer_weights[b0 + 3]
            )
            self.super_weights_m3[blk] = (
                self.layer_weights_m3[b0] + self.layer_weights_m3[b0 + 1] + self.layer_weights_m3[b0 + 2] + self.layer_weights_m3[b0 + 3]
            )
            self.super_weights_m4[blk] = (
                self.layer_weights_m4[b0] + self.layer_weights_m4[b0 + 1] + self.layer_weights_m4[b0 + 2] + self.layer_weights_m4[b0 + 3]
            )

    def _load_mtp_weights(self) -> None:
        """Load Layer-40 MTP + QSA Indexer weights directly from existing 31 GB GGUF (~0.45 GB VRAM)."""
        ldr = self.loader
        p = f"blk.{MTP_LAYER}"
        enorm = Buffer.from_numpy(ldr.get_f32(f"{p}.nextn.enorm.weight")).to(self.dev)
        hnorm = Buffer.from_numpy(ldr.get_f32(f"{p}.nextn.hnorm.weight")).to(self.dev)
        eh_proj = Buffer.from_numpy(
            np.ascontiguousarray(ldr.tensors[f"{p}.nextn.eh_proj.weight"].data.reshape(H, Q5K_2H_BYTES))
        ).to(self.dev)

        ha_norm = Buffer.from_numpy(ldr.get_f32(f"{p}.hc_attn_norm.weight").reshape(HC, H)).to(self.dev)
        ha_di_q, ha_di_s = self._to_w8(*ldr.get_w8a16(f"{p}.hc_attn_down_inject.weight"))
        ha_up = Buffer.from_numpy(
            np.ascontiguousarray(ldr.tensors[f"{p}.hc_attn_up.weight"].data.reshape(HC_DIM, Q5K_LR_BYTES))
        ).to(self.dev)

        aq_q, aq_s = ldr.get_w8a16(f"{p}.attn_q.weight")
        ak_q, ak_s = ldr.get_w8a16(f"{p}.attn_k.weight")
        av_q, av_s = ldr.get_w8a16(f"{p}.attn_v.weight")
        aqkv_q, aqkv_s = self._to_w8(
            np.ascontiguousarray(np.concatenate([aq_q, ak_q, av_q], axis=0)),
            np.ascontiguousarray(np.concatenate([aq_s, ak_s, av_s], axis=0)),
        )
        q_norm = Buffer.from_numpy(ldr.get_f32(f"{p}.attn_q_norm.weight")).to(self.dev)
        k_norm = Buffer.from_numpy(ldr.get_f32(f"{p}.attn_k_norm.weight")).to(self.dev)
        ao_q, ao_s = self._to_w8(*ldr.get_w8a16(f"{p}.attn_output.weight"))

        iq_q, iq_s = ldr.get_w8a16(f"{p}.indexer.q_proj.weight")
        ik_q, ik_s = ldr.get_w8a16(f"{p}.indexer.k_proj.weight")
        iqk_q, iqk_s = self._to_w8(
            np.ascontiguousarray(np.concatenate([iq_q, ik_q], axis=0)),
            np.ascontiguousarray(np.concatenate([iq_s, ik_s], axis=0)),
        )
        idx_q_norm = Buffer.from_numpy(ldr.get_f32(f"{p}.indexer.q_norm.weight")).to(self.dev)
        idx_k_norm = Buffer.from_numpy(ldr.get_f32(f"{p}.indexer.k_norm.weight")).to(self.dev)

        hf_norm = Buffer.from_numpy(ldr.get_f32(f"{p}.hc_ffn_norm.weight").reshape(HC, H)).to(self.dev)
        hf_di_q, hf_di_s = self._to_w8(*ldr.get_w8a16(f"{p}.hc_ffn_down_inject.weight"))
        hf_up = Buffer.from_numpy(
            np.ascontiguousarray(ldr.tensors[f"{p}.hc_ffn_up.weight"].data.reshape(HC_DIM, Q5K_LR_BYTES))
        ).to(self.dev)

        rt_q, rt_s = ldr.get_w8a16(f"{p}.ffn_gate_inp.weight")
        sg_q, sg_s = ldr.get_w8a16(f"{p}.ffn_gate_shexp.weight")
        su_q, su_s = ldr.get_w8a16(f"{p}.ffn_up_shexp.weight")
        rsh_q, rsh_s = self._to_w8(
            np.ascontiguousarray(np.concatenate([rt_q, sg_q, su_q], axis=0)),
            np.ascontiguousarray(np.concatenate([rt_s, sg_s, su_s], axis=0)),
        )
        gate_exps = Buffer.from_numpy(
            np.ascontiguousarray(ldr.tensors[f"{p}.ffn_gate_exps.weight"].data.reshape(E, MOE_INTER, Q5K_H_BYTES))
        ).to(self.dev)
        up_exps = Buffer.from_numpy(
            np.ascontiguousarray(ldr.tensors[f"{p}.ffn_up_exps.weight"].data.reshape(E, MOE_INTER, Q5K_H_BYTES))
        ).to(self.dev)
        down_exps = Buffer.from_numpy(
            np.ascontiguousarray(ldr.tensors[f"{p}.ffn_down_exps.weight"].data.reshape(E, H, Q5K_I_BYTES))
        ).to(self.dev)
        sh_d_q, sh_d_s = self._to_w8(*ldr.get_w8a16(f"{p}.ffn_down_shexp.weight"))
        sh_gate = Buffer.from_numpy(ldr.get_f32(f"{p}.ffn_gate_inp_shexp.weight")).to(self.dev)

        self.mtp_kv_prefill_weights = [
            enorm, hnorm, eh_proj,
            ha_norm, ha_di_q, ha_di_s, ha_up,
            aqkv_q, aqkv_s, q_norm, k_norm,
            iqk_q, iqk_s, idx_q_norm, idx_k_norm,
        ]
        self.mtp_base_weights = [
            enorm, hnorm, eh_proj,
            ha_norm, ha_di_q, ha_di_s, ha_up,
            aqkv_q, aqkv_s, q_norm, k_norm, ao_q, ao_s,
            iqk_q, iqk_s, idx_q_norm, idx_k_norm,
            hf_norm, hf_di_q, hf_di_s, hf_up,
            rsh_q, rsh_s, gate_exps, up_exps, down_exps,
            self._offs_m1, sh_d_q, sh_d_s, sh_gate,
        ]
        hh_norm = Buffer.from_numpy(ldr.get_f32(f"{p}.nextn.hc_head_norm.weight").reshape(HC, H)).to(self.dev)
        hh_d_q, hh_d_s = self._to_w8(*ldr.get_w8a16(f"{p}.nextn.hc_head_down.weight"))
        hh_up = Buffer.from_numpy(
            np.ascontiguousarray(ldr.tensors[f"{p}.nextn.hc_head_up.weight"].data.reshape(HC_DIM, Q5K_LR_BYTES))
        ).to(self.dev)
        self.mtp_draft_weights = self.mtp_base_weights + [hh_norm, hh_d_q, hh_d_s, hh_up, self.lm_head_q6k]
        print(f"[Qwen4MAX] Loaded Layer-40 MTP + QSA Indexer weights (free_mem={self.dev.stats['free_memory']/1e9:.1f} GB)!", flush=True)

    def _init_shared_scratch(self) -> None:
        pcap = self.initial_kv_cap // 4
        self._score_scratches: dict[int, Buffer] = {
            pcap: Buffer.from_numpy(np.zeros((64, pcap), dtype=np.float32)).to(self.dev)
        }
        self._sel_scratch = Buffer.from_numpy(np.zeros((64, TOP_POOLS), dtype=np.int32)).to(self.dev)
        self.gdn_conv_snap0: dict[int, Buffer] = {}
        self.gdn_conv_snap1: dict[int, Buffer] = {}
        self.gdn_conv_snap2: dict[int, Buffer] = {}
        self.gdn_ssm_snap0: dict[int, Buffer] = {}
        self.gdn_ssm_snap1: dict[int, Buffer] = {}
        self.gdn_ssm_snap2: dict[int, Buffer] = {}
        if self.enable_mtp:
            for il in range(N_LAYERS):
                if il not in FULL_ATTN_LAYERS:
                    self.gdn_conv_snap0[il] = Buffer.from_numpy(np.zeros((4, GDN_CONV_C), dtype=np.float32)).to(self.dev)
                    self.gdn_conv_snap1[il] = Buffer.from_numpy(np.zeros((4, GDN_CONV_C), dtype=np.float32)).to(self.dev)
                    self.gdn_ssm_snap0[il] = Buffer.from_numpy(np.zeros((GDN_HV, GDN_D, GDN_D), dtype=np.float32)).to(self.dev)
                    self.gdn_ssm_snap1[il] = Buffer.from_numpy(np.zeros((GDN_HV, GDN_D, GDN_D), dtype=np.float32)).to(self.dev)
                    if self.enable_m4:
                        self.gdn_conv_snap2[il] = Buffer.from_numpy(np.zeros((4, GDN_CONV_C), dtype=np.float32)).to(self.dev)
                        self.gdn_ssm_snap2[il] = Buffer.from_numpy(np.zeros((GDN_HV, GDN_D, GDN_D), dtype=np.float32)).to(self.dev)

    def _alloc_kv_buffers(self, cap: int) -> None:
        """Allocate fresh INT8 KV + QSA Indexer Pool buffers at capacity `cap` (multiple of 64)."""
        cap = max(256, ((cap + 63) // 64) * 64)
        pcap = cap // 4
        self.kv_cap = cap
        self.pool_cap = pcap
        if pcap not in self._score_scratches:
            self._score_scratches[pcap] = Buffer.from_numpy(np.zeros((64, pcap), dtype=np.float32)).to(self.dev)

        def _zeros_bf16(shape: tuple[int, ...]) -> Buffer:
            return Buffer.from_dlpack(np.zeros(shape, dtype=np.uint16)).view(DType.bfloat16, shape).to(self.dev)

        def _make_one() -> dict[str, Buffer]:
            return {
                "kq": Buffer.from_numpy(np.zeros((cap, ATTN_HKV, ATTN_D), dtype=np.int8)).to(self.dev),
                "ks": _zeros_bf16((cap, ATTN_HKV, ATTN_D // 32)),
                "vq": Buffer.from_numpy(np.zeros((cap, ATTN_HKV, ATTN_D), dtype=np.int8)).to(self.dev),
                "vs": _zeros_bf16((cap, ATTN_HKV, ATTN_D // 32)),
                "tail": Buffer.from_numpy(np.zeros((8, IDX_DIM), dtype=np.float32)).to(self.dev),
                "pq": Buffer.from_numpy(np.zeros((pcap, IDX_DIM), dtype=np.int8)).to(self.dev),
                "ps": _zeros_bf16((pcap, IDX_DIM // 32)),
            }

        self.qsa_caches: dict[int, dict[str, Buffer]] = {il: _make_one() for il in FULL_ATTN_LAYERS}
        if self.enable_mtp:
            self.mtp_qsa_cache: dict[str, Buffer] = _make_one()

    def _sync_bound_slot(self) -> None:
        sid = self._bound_slot_id
        if sid < 0 or sid >= len(self.slots):
            return
        s = self.slots[sid]
        s.kv_cap = self.kv_cap
        s.pool_cap = self.pool_cap
        s.qsa_caches = self.qsa_caches
        s.mtp_qsa_cache = self.mtp_qsa_cache if self.enable_mtp else None
        s.gdn_conv_states = self.gdn_conv_states
        s.gdn_ssm_states = self.gdn_ssm_states
        s.ple_conv_hist = getattr(self, "ple_conv_hist", None)
        s.pos = self.pos
        s.pos_delta = self.pos_delta
        s.mtp_pos = self.mtp_pos
        s.mtp_pending_h = getattr(self, "mtp_pending_h", None)
        s.history_tokens = self.history_tokens
        s.image_hashes = getattr(self, "image_hashes", [])
        s.has_images = bool(s.image_hashes)
        s.checkpoints = self._checkpoints

    def bind_slot(self, slot_id: int) -> None:
        """Bind a SlotState to active decoder state handles (lazy-allocates KV on first use)."""
        if not (0 <= slot_id < self.num_slots):
            raise ValueError(f"Invalid slot_id={slot_id} for num_slots={self.num_slots}")
        if self._bound_slot_id == slot_id:
            self.slots[slot_id].last_used = time.monotonic()
            return
        self._sync_bound_slot()
        self._bound_slot_id = slot_id
        s = self.slots[slot_id]
        s.last_used = time.monotonic()
        if s.kv_cap == 0:
            self._alloc_kv_buffers(self.initial_kv_cap)
            self.reset_state(shrink_kv=False)
            self._sync_bound_slot()
        else:
            self.kv_cap = s.kv_cap
            self.pool_cap = s.pool_cap
            self.qsa_caches = s.qsa_caches
            if self.enable_mtp and s.mtp_qsa_cache is not None:
                self.mtp_qsa_cache = s.mtp_qsa_cache
            self.gdn_conv_states = s.gdn_conv_states
            self.gdn_ssm_states = s.gdn_ssm_states
            assert s.ple_conv_hist is not None
            self.ple_conv_hist = s.ple_conv_hist
            self.pos = s.pos
            self.pos_delta = s.pos_delta
            self.mtp_pos = s.mtp_pos
            if s.mtp_pending_h is not None:
                self.mtp_pending_h = s.mtp_pending_h
            self.history_tokens = s.history_tokens
            self.image_hashes = list(getattr(s, "image_hashes", []))
            self._checkpoints = s.checkpoints

    def acquire_slot(
        self,
        prompt_ids: list[int] | None = None,
        has_images: bool = False,
        image_hashes: list[str] | None = None,
    ) -> int:
        """Select & bind best idle slot via prefix affinity or LRU; marks it in_use."""
        self._sync_bound_slot()
        slot_id, matched_len = select_slot_candidate(
            self.slots, prompt_ids=prompt_ids, has_images=has_images, image_hashes=image_hashes
        )
        s = self.slots[slot_id]
        s.in_use = True
        s.last_used = time.monotonic()
        self.bind_slot(slot_id)
        if matched_len == 0 and self.kv_cap > 65536:
            self.reset_state(shrink_kv=True)
        self.slots[slot_id].has_images = bool(has_images)
        self._sync_bound_slot()
        return slot_id

    def release_slot(self, slot_id: int) -> None:
        self._sync_bound_slot()
        if 0 <= slot_id < len(self.slots):
            self.slots[slot_id].in_use = False
            self.slots[slot_id].last_used = time.monotonic()

    def slot_stats(self) -> list[dict[str, Any]]:
        self._sync_bound_slot()
        now = time.monotonic()
        return [
            {
                "slot_id": s.slot_id,
                "in_use": s.in_use,
                "allocated": s.kv_cap > 0,
                "kv_cap": s.kv_cap,
                "pos": s.pos,
                "pos_delta": s.pos_delta,
                "has_images": s.has_images,
                "checkpoints": len(s.checkpoints),
                "history_len": len(s.history_tokens),
                "idle_s": round(max(0.0, now - s.last_used), 1) if (not s.in_use and s.last_used > 0) else 0.0,
            }
            for s in self.slots
        ]

    def reset_slots(self, slot_id: int | None = None, shrink_kv: bool = True) -> dict[str, Any]:
        """Reset idle KV/recurrent state on one or all slots, optionally shrinking back to initial_kv_cap."""
        self._sync_bound_slot()
        if slot_id is not None:
            sid = int(slot_id)
            if not (0 <= sid < len(self.slots)):
                raise ValueError(f"Invalid slot_id={sid} for num_slots={len(self.slots)}")
            targets = [self.slots[sid]]
        else:
            targets = list(self.slots)

        orig_sid = self._bound_slot_id
        reset_ids: list[int] = []
        skipped: list[int] = []
        for s in targets:
            if s.in_use:
                skipped.append(s.slot_id)
                continue
            if s.kv_cap > 0:
                self.bind_slot(s.slot_id)
                self.reset_state(shrink_kv=shrink_kv)
                s.has_images = False
                reset_ids.append(s.slot_id)
        if 0 <= orig_sid < len(self.slots) and orig_sid not in reset_ids and self.slots[orig_sid].kv_cap > 0:
            self.bind_slot(orig_sid)
        self._sync_bound_slot()
        return {"reset": reset_ids, "skipped_in_use": skipped}

    def shrink_idle_slots(self, max_idle_s: float = 900.0, min_kv_cap: int = 65536) -> list[int]:
        """Shrink oversized idle KV slots (e.g. 256K -> initial_kv_cap) after `max_idle_s` of inactivity."""
        if max_idle_s <= 0:
            return []
        self._sync_bound_slot()
        now = time.monotonic()
        orig_sid = self._bound_slot_id
        shrunk: list[int] = []
        for s in self.slots:
            if s.in_use or s.kv_cap <= min_kv_cap or s.last_used <= 0.0:
                continue
            if (now - s.last_used) >= max_idle_s:
                self.bind_slot(s.slot_id)
                self.reset_state(shrink_kv=True)
                s.has_images = False
                shrunk.append(s.slot_id)
        if 0 <= orig_sid < len(self.slots) and orig_sid not in shrunk and self.slots[orig_sid].kv_cap > 0:
            self.bind_slot(orig_sid)
        if shrunk:
            self._sync_bound_slot()
        return shrunk

    def _qsa_args(self, il: int | None) -> list[Buffer]:
        c = self.mtp_qsa_cache if il is None else self.qsa_caches[il]
        return [
            c["kq"], c["ks"], c["vq"], c["vs"], c["tail"], c["pq"], c["ps"],
            self._score_scratches[self.pool_cap], self._sel_scratch,
        ]

    def _ensure_kv_capacity(self, needed_tokens: int) -> None:
        """Dynamically grow INT8 KV + QSA Indexer Pool on GPU (4K->16K->64K->256K->512K->1M, 0 recompile!)."""
        if needed_tokens <= self.kv_cap:
            return
        if needed_tokens > self.max_seq:
            raise ValueError(f"Requested context {needed_tokens:,} exceeds max_seq={self.max_seq:,}")
        new_cap = self.kv_cap
        while new_cap < needed_tokens:
            if new_cap < 262_144:
                new_cap *= 4
            else:
                new_cap *= 2
        new_cap = min(self.max_seq, ((new_cap + 63) // 64) * 64)
        new_pcap = new_cap // 4
        t0 = time.perf_counter()

        def _zeros_bf16(shape: tuple[int, ...]) -> Buffer:
            return Buffer.from_dlpack(np.zeros(shape, dtype=np.uint16)).view(DType.bfloat16, shape).to(self.dev)

        def _grow_one(old: dict[str, Buffer]) -> dict[str, Buffer]:
            nkq = Buffer.from_numpy(np.zeros((new_cap, ATTN_HKV, ATTN_D), dtype=np.int8)).to(self.dev)
            nks = _zeros_bf16((new_cap, ATTN_HKV, ATTN_D // 32))
            nvq = Buffer.from_numpy(np.zeros((new_cap, ATTN_HKV, ATTN_D), dtype=np.int8)).to(self.dev)
            nvs = _zeros_bf16((new_cap, ATTN_HKV, ATTN_D // 32))
            npq = Buffer.from_numpy(np.zeros((new_pcap, IDX_DIM), dtype=np.int8)).to(self.dev)
            nps = _zeros_bf16((new_pcap, IDX_DIM // 32))
            if self.pos > 0:
                self._cp_i8_3d.execute(nkq, old["kq"])
                self._cp_bf16_3d.execute(nks, old["ks"])
                self._cp_i8_3d.execute(nvq, old["vq"])
                self._cp_bf16_3d.execute(nvs, old["vs"])
                self._cp_i8_2d.execute(npq, old["pq"])
                self._cp_bf16_2d.execute(nps, old["ps"])
            return {"kq": nkq, "ks": nks, "vq": nvq, "vs": nvs, "tail": old["tail"], "pq": npq, "ps": nps}

        for il in FULL_ATTN_LAYERS:
            self.qsa_caches[il] = _grow_one(self.qsa_caches[il])
        if self.enable_mtp:
            self.mtp_qsa_cache = _grow_one(self.mtp_qsa_cache)
        if new_pcap not in self._score_scratches:
            self._score_scratches[new_pcap] = Buffer.from_numpy(np.zeros((64, new_pcap), dtype=np.float32)).to(self.dev)
        self.kv_cap = new_cap
        self.pool_cap = new_pcap
        self._sync_bound_slot()
        self.dev.synchronize()
        print(
            f"[Qwen4MAX] Grew slot {self._bound_slot_id} paged INT8 KV cache -> {new_cap:,} tokens "
            f"in {(time.perf_counter()-t0)*1e3:.1f} ms (free_mem={self.dev.stats['free_memory']/1e9:.1f} GB)!",
            flush=True,
        )

    def reset_state(self, shrink_kv: bool = False) -> None:
        """Reset active slot's recurrent states (< 10 ms!). Keeps allocated KV capacity unless shrink_kv=True."""
        self.pos = 0
        self.pos_delta = 0
        self.history_tokens = []
        self.image_hashes = []
        self._checkpoints = []
        self.ple_conv_hist = Buffer.from_numpy(np.zeros((9, HC_DIM), dtype=np.float32)).to(self.dev)
        self.gdn_conv_states = {}
        self.gdn_ssm_states = {}

        if shrink_kv and self.kv_cap != self.initial_kv_cap:
            self._alloc_kv_buffers(self.initial_kv_cap)
        else:
            for il in FULL_ATTN_LAYERS:
                self.qsa_caches[il]["tail"] = Buffer.from_numpy(np.zeros((8, IDX_DIM), dtype=np.float32)).to(self.dev)
            if self.enable_mtp:
                self.mtp_qsa_cache["tail"] = Buffer.from_numpy(np.zeros((8, IDX_DIM), dtype=np.float32)).to(self.dev)

        for il in range(N_LAYERS):
            if il not in FULL_ATTN_LAYERS:
                self.gdn_conv_states[il] = Buffer.from_numpy(np.zeros((4, GDN_CONV_C), dtype=np.float32)).to(self.dev)
                self.gdn_ssm_states[il] = Buffer.from_numpy(np.zeros((GDN_HV, GDN_D, GDN_D), dtype=np.float32)).to(self.dev)

        if self.enable_mtp:
            self.mtp_pending_h = self._zero_streams
            self.mtp_pos = 0
        if 0 <= self._bound_slot_id < len(self.slots):
            self.slots[self._bound_slot_id].has_images = False
            self._sync_bound_slot()

    def save_checkpoint(self) -> dict[str, Any]:
        """Snapshot ONLY the ~64 MB recurrent states (GDN + PLE + 8-row indexer tails) to CPU RAM!
        INT8 KV & QSA pool caches are append-only -> ZERO bytes copied even at 512K-1M context!
        """
        cp: dict[str, Any] = {
            "pos": self.pos,
            "pos_delta": self.pos_delta,
            "tokens": list(self.history_tokens),
            "image_hashes": list(getattr(self, "image_hashes", [])),
            "ple_conv_hist": np.from_dlpack(self.ple_conv_hist.to(self.cpu_dev)).copy(),
            "gdn_conv": {il: np.from_dlpack(b.to(self.cpu_dev)).copy() for il, b in self.gdn_conv_states.items()},
            "gdn_ssm": {il: np.from_dlpack(b.to(self.cpu_dev)).copy() for il, b in self.gdn_ssm_states.items()},
            "idx_tails": {il: np.from_dlpack(self.qsa_caches[il]["tail"].to(self.cpu_dev)).copy() for il in FULL_ATTN_LAYERS},
        }
        if self.enable_mtp:
            cp["mtp_pos"] = self.mtp_pos
            cp["mtp_pending_h"] = np.from_dlpack(
                self.mtp_pending_h.view(DType.uint16, (1, HC, H)).to(self.cpu_dev)
            ).copy()
            cp["mtp_idx_tail"] = np.from_dlpack(self.mtp_qsa_cache["tail"].to(self.cpu_dev)).copy()
        return cp

    def restore_checkpoint(self, cp: dict[str, Any]) -> None:
        """Restore a ~64 MB recurrent checkpoint back to GPU (~15 ms). KV/pool slots 0..pos-1 stay intact!"""
        self.pos = int(cp["pos"])
        self.pos_delta = int(cp.get("pos_delta", 0))
        self.history_tokens = list(cp["tokens"])
        self.image_hashes = list(cp.get("image_hashes", []))
        self.ple_conv_hist = Buffer.from_numpy(cp["ple_conv_hist"]).to(self.dev)
        for il, arr in cp["gdn_conv"].items():
            self.gdn_conv_states[il] = Buffer.from_numpy(arr).to(self.dev)
        for il, arr in cp["gdn_ssm"].items():
            self.gdn_ssm_states[il] = Buffer.from_numpy(arr).to(self.dev)
        for il, arr in cp["idx_tails"].items():
            self.qsa_caches[il]["tail"] = Buffer.from_numpy(arr).to(self.dev)
        if self.enable_mtp and "mtp_pos" in cp:
            self.mtp_pos = int(cp["mtp_pos"])
            self.mtp_pending_h = Buffer.from_dlpack(cp["mtp_pending_h"]).view(DType.bfloat16, (1, HC, H)).to(self.dev)
            self.mtp_qsa_cache["tail"] = Buffer.from_numpy(cp["mtp_idx_tail"]).to(self.dev)
        self._sync_bound_slot()

    def save_snapshot_to_disk(self, path: str | Path, slot_id: int | None = None) -> dict[str, Any]:
        """Save active (or requested) slot's live KV + GDN + PLE state [0..pos) to compact .npz on disk."""
        if slot_id is not None:
            self.bind_slot(int(slot_id))
        else:
            self._sync_bound_slot()
        self.dev.synchronize()

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        pos = int(self.pos)
        pcap = pos // 4
        arrays: dict[str, np.ndarray] = {
            "pos": np.array([pos], dtype=np.int32),
            "pos_delta": np.array([self.pos_delta], dtype=np.int32),
            "mtp_pos": np.array([self.mtp_pos], dtype=np.int32),
            "has_images": np.array([1 if self.slots[self._bound_slot_id].has_images else 0], dtype=np.int8),
            "enable_mtp": np.array([1 if self.enable_mtp else 0], dtype=np.int8),
            "history_tokens": np.asarray(self.history_tokens, dtype=np.int64),
            "ple_conv_hist": np.from_dlpack(self.ple_conv_hist.to(self.cpu_dev)).copy(),
        }
        for il in range(N_LAYERS):
            if il not in FULL_ATTN_LAYERS:
                arrays[f"gdn_conv_{il}"] = np.from_dlpack(self.gdn_conv_states[il].to(self.cpu_dev)).copy()
                arrays[f"gdn_ssm_{il}"] = np.from_dlpack(self.gdn_ssm_states[il].to(self.cpu_dev)).copy()
            else:
                c = self.qsa_caches[il]
                arrays[f"qsa_{il}_kq"] = np.from_dlpack(c["kq"].to(self.cpu_dev))[:pos].copy()
                arrays[f"qsa_{il}_ks"] = np.from_dlpack(c["ks"].view(DType.uint16, (self.kv_cap, ATTN_HKV, ATTN_D // 32)).to(self.cpu_dev))[:pos].copy()
                arrays[f"qsa_{il}_vq"] = np.from_dlpack(c["vq"].to(self.cpu_dev))[:pos].copy()
                arrays[f"qsa_{il}_vs"] = np.from_dlpack(c["vs"].view(DType.uint16, (self.kv_cap, ATTN_HKV, ATTN_D // 32)).to(self.cpu_dev))[:pos].copy()
                arrays[f"qsa_{il}_tail"] = np.from_dlpack(c["tail"].to(self.cpu_dev)).copy()
                arrays[f"qsa_{il}_pq"] = np.from_dlpack(c["pq"].to(self.cpu_dev))[:pcap].copy()
                arrays[f"qsa_{il}_ps"] = np.from_dlpack(c["ps"].view(DType.uint16, (self.pool_cap, IDX_DIM // 32)).to(self.cpu_dev))[:pcap].copy()
        if self.enable_mtp:
            c = self.mtp_qsa_cache
            arrays["mtp_pending_h"] = np.from_dlpack(self.mtp_pending_h.view(DType.uint16, (1, HC, H)).to(self.cpu_dev)).copy()
            arrays["mtp_kq"] = np.from_dlpack(c["kq"].to(self.cpu_dev))[:pos].copy()
            arrays["mtp_ks"] = np.from_dlpack(c["ks"].view(DType.uint16, (self.kv_cap, ATTN_HKV, ATTN_D // 32)).to(self.cpu_dev))[:pos].copy()
            arrays["mtp_vq"] = np.from_dlpack(c["vq"].to(self.cpu_dev))[:pos].copy()
            arrays["mtp_vs"] = np.from_dlpack(c["vs"].view(DType.uint16, (self.kv_cap, ATTN_HKV, ATTN_D // 32)).to(self.cpu_dev))[:pos].copy()
            arrays["mtp_tail"] = np.from_dlpack(c["tail"].to(self.cpu_dev)).copy()
            arrays["mtp_pq"] = np.from_dlpack(c["pq"].to(self.cpu_dev))[:pcap].copy()
            arrays["mtp_ps"] = np.from_dlpack(c["ps"].view(DType.uint16, (self.pool_cap, IDX_DIM // 32)).to(self.cpu_dev))[:pcap].copy()

        tmp = p.with_name(f".tmp-{p.name}-{os.getpid()}.npz")
        try:
            np.savez(tmp, **arrays)
            tmp.replace(p)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        return {"slot": self._bound_slot_id, "pos": pos, "bytes": p.stat().st_size}

    def load_snapshot_from_disk(self, path: str | Path, slot_id: int | None = None) -> dict[str, Any]:
        """Restore a compact .npz KV + GDN + PLE snapshot from disk into a slot."""
        if slot_id is not None:
            self.bind_slot(int(slot_id))
        self.reset_state(shrink_kv=False)

        with np.load(Path(path), allow_pickle=False) as data:
            pos = int(data["pos"][0])
            self._ensure_kv_capacity(max(1, pos + 8))
            cap = self.kv_cap
            pcap_dst = self.pool_cap
            pcap_src = pos // 4

            self.pos = pos
            self.pos_delta = int(data["pos_delta"][0])
            self.history_tokens = [int(t) for t in data["history_tokens"].tolist()]
            self.slots[self._bound_slot_id].has_images = bool(int(data["has_images"][0]))
            self.ple_conv_hist = Buffer.from_numpy(np.ascontiguousarray(data["ple_conv_hist"])).to(self.dev)

            def _load_qsa(dst: dict[str, Buffer], prefix: str) -> None:
                kq = np.zeros((cap, ATTN_HKV, ATTN_D), dtype=np.int8)
                ks = np.zeros((cap, ATTN_HKV, ATTN_D // 32), dtype=np.uint16)
                vq = np.zeros((cap, ATTN_HKV, ATTN_D), dtype=np.int8)
                vs = np.zeros((cap, ATTN_HKV, ATTN_D // 32), dtype=np.uint16)
                pq = np.zeros((pcap_dst, IDX_DIM), dtype=np.int8)
                ps = np.zeros((pcap_dst, IDX_DIM // 32), dtype=np.uint16)
                if pos > 0:
                    kq[:pos] = data[f"{prefix}_kq"][:pos]
                    ks[:pos] = data[f"{prefix}_ks"][:pos]
                    vq[:pos] = data[f"{prefix}_vq"][:pos]
                    vs[:pos] = data[f"{prefix}_vs"][:pos]
                if pcap_src > 0:
                    pq[:pcap_src] = data[f"{prefix}_pq"][:pcap_src]
                    ps[:pcap_src] = data[f"{prefix}_ps"][:pcap_src]
                dst["kq"] = Buffer.from_numpy(kq).to(self.dev)
                dst["ks"] = Buffer.from_dlpack(ks).view(DType.bfloat16, ks.shape).to(self.dev)
                dst["vq"] = Buffer.from_numpy(vq).to(self.dev)
                dst["vs"] = Buffer.from_dlpack(vs).view(DType.bfloat16, vs.shape).to(self.dev)
                dst["pq"] = Buffer.from_numpy(pq).to(self.dev)
                dst["ps"] = Buffer.from_dlpack(ps).view(DType.bfloat16, ps.shape).to(self.dev)
                dst["tail"] = Buffer.from_numpy(np.ascontiguousarray(data[f"{prefix}_tail"])).to(self.dev)

            for il in range(N_LAYERS):
                if il not in FULL_ATTN_LAYERS:
                    self.gdn_conv_states[il] = Buffer.from_numpy(np.ascontiguousarray(data[f"gdn_conv_{il}"])).to(self.dev)
                    self.gdn_ssm_states[il] = Buffer.from_numpy(np.ascontiguousarray(data[f"gdn_ssm_{il}"])).to(self.dev)
                else:
                    _load_qsa(self.qsa_caches[il], f"qsa_{il}")

            if self.enable_mtp and "mtp_pos" in data:
                self.mtp_pos = int(data["mtp_pos"][0])
                self.mtp_pending_h = Buffer.from_dlpack(np.ascontiguousarray(data["mtp_pending_h"])).view(
                    DType.bfloat16, (1, HC, H)
                ).to(self.dev)
                _load_qsa(self.mtp_qsa_cache, "mtp")

        self._sync_bound_slot()
        self.dev.synchronize()
        return {"slot": self._bound_slot_id, "pos": self.pos, "pos_delta": self.pos_delta, "kv_cap": self.kv_cap}

    def unload(self) -> None:
        """Release all GPU weights, vision encoder, slot caches, and scratch buffers."""
        self.dev.synchronize()
        self.slots = [SlotState(slot_id=i) for i in range(self.num_slots)]
        self._bound_slot_id = -1
        for attr in (
            "qsa_caches", "mtp_qsa_cache", "gdn_conv_states", "gdn_ssm_states", "ple_conv_hist",
            "mtp_pending_h", "_checkpoints", "_score_scratches", "_sel_scratch", "_gdn_conv_scratch", "_gdn_conv_scratch_mid",
            "gdn_conv_snap0", "gdn_conv_snap1", "gdn_conv_snap2",
            "gdn_ssm_snap0", "gdn_ssm_snap1", "gdn_ssm_snap2",
            "_pos_cache", "_pos2_cache", "_offs_m1", "_offs_m3", "_offs_m4", "_offs_mp", "_zero_streams",
            "layer_weights", "layer_weights_m3", "layer_weights_m4", "layer_weights_mp", "layer_weights_wmma",
            "super_weights_m1", "super_weights_m3", "super_weights_m4",
            "ple_weights", "head_weights", "lm_head_q6k",
            "mtp_kv_prefill_weights", "mtp_base_weights", "mtp_draft_weights",
            "vision", "sess",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)
        import gc
        gc.collect()

    def _run_trunk_m1(self, token_id: int) -> tuple[Buffer, Buffer]:
        """Run 40-layer trunk for 1 token -> returns (streams [1,4,2048], tok_embd [1,2048])."""
        self._ensure_kv_capacity(self.pos + 1)
        e_tok = self.loader.lookup_token_embd([token_id])
        e_ple = self.loader.lookup_ple_embd([token_id], prev_tokens=self.history_tokens)
        self.history_tokens.append(int(token_id))

        e_tok_b = self._to_bf16(e_tok)
        streams = self._to_bf16(np.broadcast_to(e_tok[:, None, :], (1, HC, H)).copy())
        ple_b = self._to_bf16(e_ple)
        pos_b = self._pos_buf(self.pos)

        # Block 0 (layers 0..3, with Layer-1 PLE)
        (streams,) = self.gdn_model.execute(streams, self.gdn_conv_states[0], self.gdn_ssm_states[0], *self.layer_weights[0])
        streams, self.ple_conv_hist = self.ple_model.execute(streams, ple_b, self.ple_conv_hist, *self.ple_weights)
        (streams,) = self.gdn_model.execute(streams, self.gdn_conv_states[1], self.gdn_ssm_states[1], *self.layer_weights[1])
        (streams,) = self.gdn_model.execute(streams, self.gdn_conv_states[2], self.gdn_ssm_states[2], *self.layer_weights[2])
        (streams,) = self.attn_model.execute(streams, *self._qsa_args(3), pos_b, *self.layer_weights[3])

        # Blocks 1..9 (layers 4..39): 9 fused 4-layer super-block calls instead of 36!
        for blk in range(1, N_LAYERS // 4):
            b0 = blk * 4
            (streams,) = self.super_m1_model.execute(
                streams,
                self.gdn_conv_states[b0], self.gdn_ssm_states[b0],
                self.gdn_conv_states[b0 + 1], self.gdn_ssm_states[b0 + 1],
                self.gdn_conv_states[b0 + 2], self.gdn_ssm_states[b0 + 2],
                *self._qsa_args(b0 + 3), pos_b,
                *self.super_weights_m1[blk],
            )
        self.pos += 1
        return streams, e_tok_b

    def step(self, token_id: int, return_logits: bool = True, sync_mtp: bool = False) -> np.ndarray | None:
        """Fast single-token decode (with QSA sparse INT8 KV!)."""
        p_k = self.pos
        streams, e_tok_b = self._run_trunk_m1(token_id)
        if sync_mtp and self.enable_mtp:
            self.mtp_kv_model.execute(
                e_tok_b, self.mtp_pending_h, *self._qsa_args(None), self._pos_buf(p_k),
                *self.mtp_base_weights,
            )
            self.mtp_pending_h = streams
            self.mtp_pos = self.pos
        if not return_logits:
            return None
        (logits_b,) = self.head_model.execute(streams, *self.head_weights)
        return np.from_dlpack(logits_b.to(self.cpu_dev))[0].copy()

    def _run_trunk_mp(self, token_ids: list[int]) -> tuple[Buffer, np.ndarray]:
        """Run 40-layer trunk on prefill_chunk (16) tokens simultaneously!"""
        C = self.prefill_chunk
        assert len(token_ids) == C
        self._ensure_kv_capacity(self.pos + C)
        e_tok = self.loader.lookup_token_embd(token_ids)
        e_ple = self.loader.lookup_ple_embd(token_ids, prev_tokens=self.history_tokens)
        self.history_tokens.extend(int(t) for t in token_ids)

        streams = self._to_bf16(np.broadcast_to(e_tok[:, None, :], (C, HC, H)).copy())
        ple_b = self._to_bf16(e_ple)
        pos_b = self._pos_buf(self.pos)

        for il in range(N_LAYERS):
            if il == PLE_LAYER:
                streams, self.ple_conv_hist = self.ple_mp_model.execute(streams, ple_b, self.ple_conv_hist, *self.ple_weights)
            if il in FULL_ATTN_LAYERS:
                (streams,) = self.attn_mp_model.execute(streams, *self._qsa_args(il), pos_b, *self.layer_weights_mp[il])
            else:
                (streams,) = self.gdn_mp_model.execute(
                    streams, self.gdn_conv_states[il], self.gdn_ssm_states[il], *self.layer_weights_mp[il]
                )
        self.pos += C
        return streams, e_tok

    def _run_trunk_wmma(self, token_ids: list[int], chunk_size: int | None = None) -> tuple[Buffer, np.ndarray]:
        """Stage 7/8 + Mid-tier: Run 40-layer Hybrid WMMA + QSA Sparse trunk on 512 or 128 tokens!"""
        W = self.prefill_wmma_chunk if chunk_size is None else int(chunk_size)
        assert len(token_ids) == W
        if W == self.prefill_wmma_chunk:
            ple_m, gdn_m, attn_m, scratch = (
                self.ple_wmma_model, self.gdn_wmma_model, self.attn_wmma_model, self._gdn_conv_scratch
            )
        elif W == self.prefill_wmma_mid_chunk:
            ple_m, gdn_m, attn_m, scratch = (
                self.ple_wmma_mid_model, self.gdn_wmma_mid_model, self.attn_wmma_mid_model, self._gdn_conv_scratch_mid
            )
        else:
            raise ValueError(f"Unsupported WMMA chunk size {W}")
        self._ensure_kv_capacity(self.pos + W)
        e_tok = self.loader.lookup_token_embd(token_ids)
        e_ple = self.loader.lookup_ple_embd(token_ids, prev_tokens=self.history_tokens)
        self.history_tokens.extend(int(t) for t in token_ids)

        streams = self._to_bf16(np.broadcast_to(e_tok[:, None, :], (W, HC, H)).copy())
        ple_b = self._to_bf16(e_ple)
        pos_b = self._pos_buf(self.pos)

        for il in range(N_LAYERS):
            if il == PLE_LAYER:
                streams, self.ple_conv_hist = ple_m.execute(streams, ple_b, self.ple_conv_hist, *self.ple_weights)
            if il in FULL_ATTN_LAYERS:
                (streams,) = attn_m.execute(streams, *self._qsa_args(il), pos_b, *self.layer_weights_wmma[il])
            else:
                (streams,) = gdn_m.execute(
                    streams, self.gdn_conv_states[il], self.gdn_ssm_states[il],
                    scratch, *self.layer_weights_wmma[il]
                )
        self.pos += W
        return streams, e_tok

    def _run_mtp_kv_batch(self, streams_c: Buffer, e_tok_c: np.ndarray, p_start: int, C: int) -> Buffer:
        """Populate Layer-40 MTP INT8 KV + QSA Indexer Pool for a batch of C (16, 128, or 512) tokens!"""
        s_u16 = np.from_dlpack(streams_c.view(DType.uint16, (C, HC, H)).to(self.cpu_dev)).copy()
        prev_u16 = np.from_dlpack(self.mtp_pending_h.view(DType.uint16, (1, HC, H)).to(self.cpu_dev)).copy()
        h_batch_u16 = np.ascontiguousarray(np.concatenate([prev_u16, s_u16[:-1]], axis=0))
        h_batch = Buffer.from_dlpack(h_batch_u16).view(DType.bfloat16, (C, HC, H)).to(self.dev)
        e_batch = self._to_bf16(e_tok_c)
        pos_b = self._pos_buf(p_start)
        if C == self.prefill_wmma_chunk:
            model = self.mtp_kv_m128_model
        elif C == self.prefill_wmma_mid_chunk:
            model = self.mtp_kv_mid_model
        else:
            model = self.mtp_kv_m16_model
        model.execute(e_batch, h_batch, *self._qsa_args(None), pos_b, *self.mtp_kv_prefill_weights)
        self.mtp_pending_h = Buffer.from_dlpack(np.ascontiguousarray(s_u16[C - 1 : C])).view(
            DType.bfloat16, (1, HC, H)
        ).to(self.dev)
        self.mtp_pos = p_start + C
        return self.mtp_pending_h

    def prefill(
        self,
        token_ids: list[int],
        sync_mtp: bool = True,
        use_wmma: bool = True,
        emit_logits: bool = True,
        yield_hook: Callable[[], None] | None = None,
    ) -> np.ndarray | None:
        """Fast hybrid prompt prefill (M=512 -> M=128 WMMA -> M=16 -> M=1 tail) -> logits [VOCAB] for last token!"""
        assert len(token_ids) >= 1
        n = len(token_ids)
        self._ensure_kv_capacity(self.pos + n + 8)
        W = self.prefill_wmma_chunk
        WM = self.prefill_wmma_mid_chunk
        C = self.prefill_chunk
        idx = 0
        last_streams: Buffer | None = None

        if not (self.enable_mtp and sync_mtp):
            if use_wmma:
                while idx + W <= n:
                    last_streams, _ = self._run_trunk_wmma(token_ids[idx : idx + W], chunk_size=W)
                    idx += W
                    if yield_hook is not None and idx < n:
                        yield_hook()
                while idx + WM <= n:
                    last_streams, _ = self._run_trunk_wmma(token_ids[idx : idx + WM], chunk_size=WM)
                    idx += WM
                    if yield_hook is not None and idx < n:
                        yield_hook()
            mp_chunks = 0
            while idx + C <= n:
                last_streams, _ = self._run_trunk_mp(token_ids[idx : idx + C])
                idx += C
                mp_chunks += 1
                if yield_hook is not None and mp_chunks % 4 == 0 and idx < n:
                    yield_hook()
            while idx < n:
                last_streams, _ = self._run_trunk_m1(token_ids[idx])
                idx += 1
            if not emit_logits:
                return None
            assert last_streams is not None
            b_sz = int(last_streams.shape[0])
            if b_sz > 1:
                s_u16 = np.from_dlpack(last_streams.view(DType.uint16, (b_sz, HC, H)).to(self.cpu_dev))
                last_streams = Buffer.from_dlpack(np.ascontiguousarray(s_u16[b_sz - 1 : b_sz])).view(DType.bfloat16, (1, HC, H)).to(self.dev)
            (logits_b,) = self.head_model.execute(last_streams, *self.head_weights)
            return np.from_dlpack(logits_b.to(self.cpu_dev))[0].copy()

        # With MTP enabled: M=512 -> M=128 WMMA + batched WMMA MTP-KV fill -> M=16 -> M=1 tail!
        if use_wmma:
            while idx + W <= n:
                chunk = token_ids[idx : idx + W]
                p_start = self.pos
                streams_w, e_tok_w = self._run_trunk_wmma(chunk, chunk_size=W)
                last_streams = self._run_mtp_kv_batch(streams_w, e_tok_w, p_start, W)
                idx += W
                if yield_hook is not None and idx < n:
                    yield_hook()
            while idx + WM <= n:
                chunk = token_ids[idx : idx + WM]
                p_start = self.pos
                streams_w, e_tok_w = self._run_trunk_wmma(chunk, chunk_size=WM)
                last_streams = self._run_mtp_kv_batch(streams_w, e_tok_w, p_start, WM)
                idx += WM
                if yield_hook is not None and idx < n:
                    yield_hook()

        mp_chunks = 0
        while idx + C <= n:
            chunk = token_ids[idx : idx + C]
            p_start = self.pos
            streams_c, e_tok_c = self._run_trunk_mp(chunk)
            if use_wmma:
                last_streams = self._run_mtp_kv_batch(streams_c, e_tok_c, p_start, C)
            else:
                s_u16 = np.from_dlpack(streams_c.view(DType.uint16, (C, HC, H)).to(self.cpu_dev)).copy()
                for k in range(C):
                    e_b = self._to_bf16(e_tok_c[k : k + 1])
                    p_k = p_start + k
                    self.mtp_kv_model.execute(
                        e_b, self.mtp_pending_h, *self._qsa_args(None), self._pos_buf(p_k),
                        *self.mtp_base_weights,
                    )
                    self.mtp_pending_h = Buffer.from_dlpack(np.ascontiguousarray(s_u16[k : k + 1])).view(
                        DType.bfloat16, (1, HC, H)
                    ).to(self.dev)
                self.mtp_pos = p_start + C
                last_streams = self.mtp_pending_h
            idx += C
            mp_chunks += 1
            if yield_hook is not None and mp_chunks % 4 == 0 and idx < n:
                yield_hook()

        while idx < n:
            p_k = self.pos
            streams_1, e_tok_b = self._run_trunk_m1(token_ids[idx])
            self.mtp_kv_model.execute(
                e_tok_b, self.mtp_pending_h, *self._qsa_args(None), self._pos_buf(p_k),
                *self.mtp_base_weights,
            )
            self.mtp_pending_h = streams_1
            self.mtp_pos = p_k + 1
            last_streams = streams_1
            idx += 1

        if not emit_logits:
            return None
        assert last_streams is not None
        (logits_b,) = self.head_model.execute(last_streams, *self.head_weights)
        return np.from_dlpack(logits_b.to(self.cpu_dev))[0].copy()

    def prefill_multimodal(
        self,
        token_ids: list[int],
        image_embeddings: list[np.ndarray],
        image_grids: list[tuple[int, int, int]],
        image_pad_id: int = IMAGE_PAD_ID,
        sync_mtp: bool = True,
        emit_logits: bool = True,
        yield_hook: Callable[[], None] | None = None,
    ) -> np.ndarray | None:
        """Multimodal prompt prefill with ViT patch embeddings + 3D IMRoPE coordinates!"""
        assert self.has_vision, "Decoder initialized without mmproj_path (vision disabled)"
        n = len(token_ids)
        assert n >= 1
        self.reset_state(shrink_kv=False)
        self._ensure_kv_capacity(n + 8)

        e_tok = self.loader.lookup_token_embd(token_ids).copy()
        img_idx = 0
        i = 0
        while i < n:
            if token_ids[i] == image_pad_id:
                span_start = i
                while i < n and token_ids[i] == image_pad_id:
                    i += 1
                emb = np.asarray(image_embeddings[img_idx], dtype=np.float32)
                assert emb.shape == (i - span_start, H), f"Image emb shape {emb.shape} mismatch for span {i - span_start}"
                e_tok[span_start:i] = emb
                img_idx += 1
            else:
                i += 1
        assert img_idx == len(image_embeddings), f"Used {img_idx} embeddings of {len(image_embeddings)}"

        e_ple = self.loader.lookup_ple_embd(token_ids, prev_tokens=[])
        pos_thw, pos_delta = compute_mrope_positions(token_ids, image_grids, image_pad_id=image_pad_id, start_pos=0)
        self.history_tokens.extend(int(t) for t in token_ids)

        C = self.prefill_chunk
        idx = 0
        last_streams: Buffer | None = None
        do_mtp = self.enable_mtp and sync_mtp

        while idx + C <= n:
            p_start = idx
            e_tok_c = e_tok[idx : idx + C]
            e_ple_c = e_ple[idx : idx + C]
            thw_c = Buffer.from_numpy(np.ascontiguousarray(pos_thw[idx : idx + C])).to(self.dev)
            pos_b = self._pos_buf(p_start, delta=0)

            streams_c = self._to_bf16(np.broadcast_to(e_tok_c[:, None, :], (C, HC, H)).copy())
            ple_b = self._to_bf16(e_ple_c)
            for il in range(N_LAYERS):
                if il == PLE_LAYER:
                    streams_c, self.ple_conv_hist = self.ple_mp_model.execute(
                        streams_c, ple_b, self.ple_conv_hist, *self.ple_weights
                    )
                if il in FULL_ATTN_LAYERS:
                    (streams_c,) = self.attn_mrope_mp_model.execute(
                        streams_c, *self._qsa_args(il), pos_b, thw_c, *self.layer_weights_mp[il]
                    )
                else:
                    (streams_c,) = self.gdn_mp_model.execute(
                        streams_c, self.gdn_conv_states[il], self.gdn_ssm_states[il], *self.layer_weights_mp[il]
                    )
            self.pos = p_start + C
            if do_mtp:
                s_u16 = np.from_dlpack(streams_c.view(DType.uint16, (C, HC, H)).to(self.cpu_dev)).copy()
                prev_u16 = np.from_dlpack(self.mtp_pending_h.view(DType.uint16, (1, HC, H)).to(self.cpu_dev)).copy()
                h_batch = Buffer.from_dlpack(np.ascontiguousarray(np.concatenate([prev_u16, s_u16[:-1]], axis=0))).view(
                    DType.bfloat16, (C, HC, H)
                ).to(self.dev)
                self.mtp_kv_mrope_m16_model.execute(
                    self._to_bf16(e_tok_c), h_batch, *self._qsa_args(None), pos_b, thw_c, *self.mtp_kv_prefill_weights
                )
                self.mtp_pending_h = Buffer.from_dlpack(np.ascontiguousarray(s_u16[C - 1 : C])).view(
                    DType.bfloat16, (1, HC, H)
                ).to(self.dev)
                self.mtp_pos = self.pos
            last_streams = streams_c
            idx += C
            if yield_hook is not None and (idx // C) % 4 == 0 and idx < n:
                yield_hook()

        while idx < n:
            e_tok_1 = e_tok[idx : idx + 1]
            e_ple_1 = e_ple[idx : idx + 1]
            thw_1 = Buffer.from_numpy(np.ascontiguousarray(pos_thw[idx : idx + 1])).to(self.dev)
            delta_tail = (int(pos_thw[idx - 3, 0]) - (idx - 3)) if (idx & 3) == 3 and idx >= 3 else 0
            pos_b = self._pos_buf(idx, delta=delta_tail)

            streams_1 = self._to_bf16(np.broadcast_to(e_tok_1[:, None, :], (1, HC, H)).copy())
            ple_b = self._to_bf16(e_ple_1)
            for il in range(N_LAYERS):
                if il == PLE_LAYER:
                    streams_1, self.ple_conv_hist = self.ple_model.execute(
                        streams_1, ple_b, self.ple_conv_hist, *self.ple_weights
                    )
                if il in FULL_ATTN_LAYERS:
                    (streams_1,) = self.attn_mrope_m1_model.execute(
                        streams_1, *self._qsa_args(il), pos_b, thw_1, *self.layer_weights[il]
                    )
                else:
                    (streams_1,) = self.gdn_model.execute(
                        streams_1, self.gdn_conv_states[il], self.gdn_ssm_states[il], *self.layer_weights[il]
                    )
            self.pos = idx + 1
            if do_mtp:
                self.mtp_kv_mrope_m1_model.execute(
                    self._to_bf16(e_tok_1), self.mtp_pending_h, *self._qsa_args(None), pos_b, thw_1,
                    *self.mtp_base_weights,
                )
                self.mtp_pending_h = streams_1
                self.mtp_pos = self.pos
            last_streams = streams_1
            idx += 1

        self.pos_delta = pos_delta
        if not emit_logits:
            return None
        assert last_streams is not None
        b_sz = int(last_streams.shape[0])
        if b_sz > 1:
            s_u16 = np.from_dlpack(last_streams.view(DType.uint16, (b_sz, HC, H)).to(self.cpu_dev))
            last_streams = Buffer.from_dlpack(np.ascontiguousarray(s_u16[b_sz - 1 : b_sz])).view(
                DType.bfloat16, (1, HC, H)
            ).to(self.dev)
        (logits_b,) = self.head_model.execute(last_streams, *self.head_weights)
        return np.from_dlpack(logits_b.to(self.cpu_dev))[0].copy()

    def prefill_multimodal_cached(
        self,
        token_ids: list[int],
        image_embeddings: list[np.ndarray],
        image_grids: list[tuple[int, int, int]],
        image_hashes: list[str],
        image_pad_id: int = IMAGE_PAD_ID,
        sync_mtp: bool = True,
        emit_logits: bool = True,
        save_cp: bool = True,
        yield_hook: Callable[[], None] | None = None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Prefix-cached multimodal prefill reusing live KV / checkpoints when text + image hashes match."""
        assert self.has_vision, "Decoder initialized without mmproj_path (vision disabled)"
        n = len(token_ids)
        assert n >= 1
        mtp_ok = (not (self.enable_mtp and sync_mtp)) or (self.mtp_pos == self.pos)
        hit_type = "miss"
        reused = 0
        n_prefix_imgs = 0

        n_live = len(self.history_tokens)
        live_imgs = _count_image_spans(token_ids, n_live, image_pad_id=image_pad_id) if n_live > 0 else 0
        live_hashes = getattr(self, "image_hashes", [])
        if (
            mtp_ok
            and 0 < n_live < n
            and token_ids[:n_live] == self.history_tokens
            and live_imgs is not None
            and len(live_hashes) == live_imgs
            and live_hashes == image_hashes[:live_imgs]
        ):
            hit_type = "live"
            reused = n_live
            n_prefix_imgs = live_imgs
        else:
            best_idx = -1
            best_imgs = 0
            for ci in range(len(self._checkpoints) - 1, -1, -1):
                cp = self._checkpoints[ci]
                cp_toks = cp["tokens"]
                n_cp = len(cp_toks)
                cp_mtp_ok = (not (self.enable_mtp and sync_mtp)) or (cp.get("mtp_pos") == n_cp)
                cp_imgs = _count_image_spans(token_ids, n_cp, image_pad_id=image_pad_id) if n_cp > 0 else 0
                cp_hashes = cp.get("image_hashes", [])
                if (
                    cp_mtp_ok
                    and 0 < n_cp < n
                    and token_ids[:n_cp] == cp_toks
                    and cp_imgs is not None
                    and len(cp_hashes) == cp_imgs
                    and cp_hashes == image_hashes[:cp_imgs]
                ):
                    best_idx = ci
                    best_imgs = cp_imgs
                    break
            if best_idx >= 0:
                cp = self._checkpoints[best_idx]
                self.restore_checkpoint(cp)
                self._checkpoints = self._checkpoints[: best_idx + 1]
                hit_type = "checkpoint"
                reused = int(cp["pos"])
                n_prefix_imgs = best_imgs
            else:
                self.reset_state(shrink_kv=False)
                hit_type = "miss"
                reused = 0
                n_prefix_imgs = 0

        pos_thw_full, final_pos_delta = compute_mrope_positions(
            token_ids, image_grids, image_pad_id=image_pad_id, start_pos=0
        )
        suffix = token_ids[reused:]
        logits0: np.ndarray | None = None

        if image_pad_id not in suffix:
            self.pos_delta = int(pos_thw_full[reused, 0]) - reused
            if save_cp and self.max_checkpoints > 0 and len(suffix) >= 64:
                split_n = len(suffix) - 16
                self.prefill(suffix[:split_n], sync_mtp=sync_mtp, use_wmma=True, emit_logits=False, yield_hook=yield_hook)
                self._save_cp_dedup()
                logits0 = self.prefill(
                    suffix[split_n:], sync_mtp=sync_mtp, use_wmma=True, emit_logits=emit_logits, yield_hook=yield_hook
                )
            else:
                logits0 = self.prefill(
                    suffix, sync_mtp=sync_mtp, use_wmma=True, emit_logits=emit_logits, yield_hook=yield_hook
                )
        else:
            first_img_abs = reused + suffix.index(image_pad_id)
            last_img_end = n
            while last_img_end > first_img_abs and token_ids[last_img_end - 1] != image_pad_id:
                last_img_end -= 1

            if first_img_abs > reused:
                self.pos_delta = int(pos_thw_full[reused, 0]) - reused
                self.prefill(
                    token_ids[reused:first_img_abs],
                    sync_mtp=sync_mtp,
                    use_wmma=True,
                    emit_logits=False,
                    yield_hook=yield_hook,
                )
                if save_cp and self.max_checkpoints > 0 and self.pos >= 64:
                    self._save_cp_dedup()

            self._ensure_kv_capacity(n + 8)
            span_ids = token_ids[first_img_abs:last_img_end]
            span_len = len(span_ids)
            e_tok = self.loader.lookup_token_embd(span_ids).copy()
            img_idx = n_prefix_imgs
            si = 0
            while si < span_len:
                if span_ids[si] == image_pad_id:
                    s0 = si
                    while si < span_len and span_ids[si] == image_pad_id:
                        si += 1
                    emb = np.asarray(image_embeddings[img_idx], dtype=np.float32)
                    assert emb.shape == (si - s0, H), f"Image emb shape {emb.shape} mismatch for span {si - s0}"
                    e_tok[s0:si] = emb
                    img_idx += 1
                else:
                    si += 1
            assert img_idx == len(image_embeddings), f"Used {img_idx} embeddings of {len(image_embeddings)}"

            e_ple = self.loader.lookup_ple_embd(span_ids, prev_tokens=self.history_tokens)
            self.history_tokens.extend(int(t) for t in span_ids)
            thw_span = pos_thw_full[first_img_abs:last_img_end]
            C = self.prefill_chunk
            do_mtp = self.enable_mtp and sync_mtp
            last_streams: Buffer | None = None
            rel = 0

            def _step_m1(r_idx: int) -> Buffer:
                abs_idx = first_img_abs + r_idx
                e_tok_1 = e_tok[r_idx : r_idx + 1]
                e_ple_1 = e_ple[r_idx : r_idx + 1]
                thw_1 = Buffer.from_numpy(np.ascontiguousarray(thw_span[r_idx : r_idx + 1])).to(self.dev)
                delta_tail = (int(pos_thw_full[abs_idx - 3, 0]) - (abs_idx - 3)) if (abs_idx & 3) == 3 and abs_idx >= 3 else 0
                pos_b = self._pos_buf(abs_idx, delta=delta_tail)
                streams_1 = self._to_bf16(np.broadcast_to(e_tok_1[:, None, :], (1, HC, H)).copy())
                ple_b = self._to_bf16(e_ple_1)
                for il in range(N_LAYERS):
                    if il == PLE_LAYER:
                        streams_1, self.ple_conv_hist = self.ple_model.execute(
                            streams_1, ple_b, self.ple_conv_hist, *self.ple_weights
                        )
                    if il in FULL_ATTN_LAYERS:
                        (streams_1,) = self.attn_mrope_m1_model.execute(
                            streams_1, *self._qsa_args(il), pos_b, thw_1, *self.layer_weights[il]
                        )
                    else:
                        (streams_1,) = self.gdn_model.execute(
                            streams_1, self.gdn_conv_states[il], self.gdn_ssm_states[il], *self.layer_weights[il]
                        )
                self.pos = abs_idx + 1
                if do_mtp:
                    self.mtp_kv_mrope_m1_model.execute(
                        self._to_bf16(e_tok_1), self.mtp_pending_h, *self._qsa_args(None), pos_b, thw_1,
                        *self.mtp_base_weights,
                    )
                    self.mtp_pending_h = streams_1
                    self.mtp_pos = self.pos
                return streams_1

            while rel < span_len and (self.pos & 3) != 0:
                last_streams = _step_m1(rel)
                rel += 1

            mp_chunks = 0
            while rel + C <= span_len:
                p_start = self.pos
                e_tok_c = e_tok[rel : rel + C]
                e_ple_c = e_ple[rel : rel + C]
                thw_c = Buffer.from_numpy(np.ascontiguousarray(thw_span[rel : rel + C])).to(self.dev)
                pos_b = self._pos_buf(p_start, delta=0)
                streams_c = self._to_bf16(np.broadcast_to(e_tok_c[:, None, :], (C, HC, H)).copy())
                ple_b = self._to_bf16(e_ple_c)
                for il in range(N_LAYERS):
                    if il == PLE_LAYER:
                        streams_c, self.ple_conv_hist = self.ple_mp_model.execute(
                            streams_c, ple_b, self.ple_conv_hist, *self.ple_weights
                        )
                    if il in FULL_ATTN_LAYERS:
                        (streams_c,) = self.attn_mrope_mp_model.execute(
                            streams_c, *self._qsa_args(il), pos_b, thw_c, *self.layer_weights_mp[il]
                        )
                    else:
                        (streams_c,) = self.gdn_mp_model.execute(
                            streams_c, self.gdn_conv_states[il], self.gdn_ssm_states[il], *self.layer_weights_mp[il]
                        )
                self.pos = p_start + C
                if do_mtp:
                    s_u16 = np.from_dlpack(streams_c.view(DType.uint16, (C, HC, H)).to(self.cpu_dev)).copy()
                    prev_u16 = np.from_dlpack(self.mtp_pending_h.view(DType.uint16, (1, HC, H)).to(self.cpu_dev)).copy()
                    h_batch = Buffer.from_dlpack(np.ascontiguousarray(np.concatenate([prev_u16, s_u16[:-1]], axis=0))).view(
                        DType.bfloat16, (C, HC, H)
                    ).to(self.dev)
                    self.mtp_kv_mrope_m16_model.execute(
                        self._to_bf16(e_tok_c), h_batch, *self._qsa_args(None), pos_b, thw_c, *self.mtp_kv_prefill_weights
                    )
                    self.mtp_pending_h = Buffer.from_dlpack(np.ascontiguousarray(s_u16[C - 1 : C])).view(
                        DType.bfloat16, (1, HC, H)
                    ).to(self.dev)
                    self.mtp_pos = self.pos
                last_streams = streams_c
                rel += C
                mp_chunks += 1
                if yield_hook is not None and mp_chunks % 4 == 0 and rel < span_len:
                    yield_hook()

            while rel < span_len:
                last_streams = _step_m1(rel)
                rel += 1

            self.image_hashes = list(image_hashes)
            self.pos_delta = final_pos_delta
            if 0 <= self._bound_slot_id < len(self.slots):
                self.slots[self._bound_slot_id].has_images = bool(self.image_hashes)
                self._sync_bound_slot()

            if last_img_end < n:
                tail_txt = token_ids[last_img_end:]
                if save_cp and self.max_checkpoints > 0 and len(tail_txt) >= 64:
                    split_n = len(tail_txt) - 16
                    self.prefill(tail_txt[:split_n], sync_mtp=sync_mtp, use_wmma=True, emit_logits=False, yield_hook=yield_hook)
                    self._save_cp_dedup()
                    logits0 = self.prefill(
                        tail_txt[split_n:], sync_mtp=sync_mtp, use_wmma=True, emit_logits=emit_logits, yield_hook=yield_hook
                    )
                else:
                    logits0 = self.prefill(
                        tail_txt, sync_mtp=sync_mtp, use_wmma=True, emit_logits=emit_logits, yield_hook=yield_hook
                    )
            elif emit_logits:
                assert last_streams is not None
                b_sz = int(last_streams.shape[0])
                if b_sz > 1:
                    s_u16 = np.from_dlpack(last_streams.view(DType.uint16, (b_sz, HC, H)).to(self.cpu_dev))
                    last_streams = Buffer.from_dlpack(np.ascontiguousarray(s_u16[b_sz - 1 : b_sz])).view(
                        DType.bfloat16, (1, HC, H)
                    ).to(self.dev)
                (logits_b,) = self.head_model.execute(last_streams, *self.head_weights)
                logits0 = np.from_dlpack(logits_b.to(self.cpu_dev))[0].copy()

        if save_cp and self.max_checkpoints > 0 and self.pos >= 64:
            self._save_cp_dedup()

        return logits0, {
            "hit_type": hit_type,
            "cached_tokens": reused,
            "prefilled_tokens": len(suffix),
            "total_prompt_tokens": n,
        }

    def _save_cp_dedup(self) -> None:
        if self.max_checkpoints <= 0 or self.pos < 32:
            return
        if not self._checkpoints or self._checkpoints[-1]["pos"] != self.pos:
            self._checkpoints.append(self.save_checkpoint())
            while len(self._checkpoints) > self.max_checkpoints:
                # Keep earliest checkpoint (long system/doc prefix) + most recent checkpoints
                self._checkpoints.pop(1)

    def prefill_cached(
        self,
        prompt_ids: list[int],
        sync_mtp: bool = True,
        use_wmma: bool = True,
        save_cp: bool = True,
        yield_hook: Callable[[], None] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Multi-turn prompt prefix-cached prefill!
        1) Exact live continuation (0 ms restore, 0 KV copy): if live `history_tokens` is a strict prefix of `prompt_ids`.
        2) Deepest matching recurrent checkpoint (~15 ms restore, 0 KV copy): handles ChatML <think> stripping & branching!
        3) Full reset & prefill on cache miss.
        """
        assert len(prompt_ids) >= 1
        mtp_ok = (not (self.enable_mtp and sync_mtp)) or (self.mtp_pos == self.pos)
        hit_type = "miss"
        reused = 0

        # 1) Check live continuation (most common raw/non-thinking continuation: 0 ms restore!)
        n_live = len(self.history_tokens)
        if mtp_ok and not getattr(self, "image_hashes", []) and 0 < n_live < len(prompt_ids) and prompt_ids[:n_live] == self.history_tokens:
            hit_type = "live"
            reused = n_live
        else:
            # 2) Search saved checkpoints (deepest first) for strict prefix match
            best_idx = -1
            for ci in range(len(self._checkpoints) - 1, -1, -1):
                cp_toks = self._checkpoints[ci]["tokens"]
                n_cp = len(cp_toks)
                cp_mtp_ok = (not (self.enable_mtp and sync_mtp)) or (self._checkpoints[ci].get("mtp_pos") == n_cp)
                if cp_mtp_ok and not self._checkpoints[ci].get("image_hashes") and 0 < n_cp < len(prompt_ids) and prompt_ids[:n_cp] == cp_toks:
                    best_idx = ci
                    break
            if best_idx >= 0:
                cp = self._checkpoints[best_idx]
                self.restore_checkpoint(cp)
                # Invalidate any deeper checkpoints whose KV suffix is about to be overwritten!
                self._checkpoints = self._checkpoints[: best_idx + 1]
                hit_type = "checkpoint"
                reused = int(cp["pos"])
            else:
                self.reset_state(shrink_kv=False)
                hit_type = "miss"
                reused = 0

        suffix = prompt_ids[reused:]
        # Save a pre-tail checkpoint 16 tokens before the end so ChatML <think>\n\n</think>\n\n
        # stripping on the next turn still reuses ~99.5% of the prompt KV cache!
        if save_cp and self.max_checkpoints > 0 and len(suffix) >= 64:
            split_n = len(suffix) - 16
            self.prefill(suffix[:split_n], sync_mtp=sync_mtp, use_wmma=use_wmma, emit_logits=False, yield_hook=yield_hook)
            self._save_cp_dedup()
            logits0 = self.prefill(suffix[split_n:], sync_mtp=sync_mtp, use_wmma=use_wmma, emit_logits=True, yield_hook=yield_hook)
        else:
            logits0 = self.prefill(suffix, sync_mtp=sync_mtp, use_wmma=use_wmma, emit_logits=True, yield_hook=yield_hook)
        assert logits0 is not None

        if save_cp and self.max_checkpoints > 0 and self.pos >= 64:
            self._save_cp_dedup()

        return logits0, {
            "hit_type": hit_type,
            "cached_tokens": reused,
            "prefilled_tokens": len(suffix),
            "total_prompt_tokens": len(prompt_ids),
        }

    @staticmethod
    def apply_penalties(
        logits: np.ndarray,
        recent_tokens: list[int] | None = None,
        repeat_penalty: float = 1.0,
        presence_penalty: float = 0.0,
    ) -> np.ndarray:
        z = logits.astype(np.float32, copy=True)
        if recent_tokens and (repeat_penalty != 1.0 or presence_penalty != 0.0):
            seen = np.unique(np.asarray(recent_tokens[-256:], dtype=np.int64))
            seen = seen[(seen >= 0) & (seen < z.shape[0])]
            if len(seen) > 0:
                if repeat_penalty != 1.0:
                    vals = z[seen]
                    z[seen] = np.where(vals > 0.0, vals / repeat_penalty, vals * repeat_penalty)
                if presence_penalty != 0.0:
                    z[seen] -= float(presence_penalty)
        return z

    @staticmethod
    def _logits_to_probs(
        logits: np.ndarray,
        temperature: float,
        top_p: float = 0.95,
        top_k: int = 0,
        min_p: float = 0.0,
        recent_tokens: list[int] | None = None,
        repeat_penalty: float = 1.0,
        presence_penalty: float = 0.0,
    ) -> np.ndarray:
        """Fast float32 penalties + temperature + top_k + min_p + top_p nucleus distribution."""
        z = Qwen4MAXDecoder.apply_penalties(
            logits,
            recent_tokens=recent_tokens,
            repeat_penalty=repeat_penalty,
            presence_penalty=presence_penalty,
        )
        z = z / float(temperature)
        z -= np.max(z)
        p = np.exp(z)
        p /= np.sum(p)

        cand_k = int(top_k) if top_k and top_k > 0 else 256
        cand_k = min(len(p), max(1, cand_k))
        cand = np.argpartition(p, -cand_k)[-cand_k:] if cand_k < len(p) else np.arange(len(p))
        order = cand[np.argsort(p[cand])[::-1]]
        p_ord = p[order]

        if min_p and min_p > 0.0 and len(p_ord) > 1:
            thresh = float(min_p) * float(p_ord[0])
            keep_m = p_ord >= thresh
            if not np.any(keep_m):
                keep_m[0] = True
            order = order[keep_m]
            p_ord = p_ord[keep_m]
            p_ord = p_ord / np.sum(p_ord)

        if 0.0 < top_p < 1.0 and len(p_ord) > 1:
            cdf = np.cumsum(p_ord)
            cut = int(np.searchsorted(cdf, top_p)) + 1
            order = order[:cut]
            p_ord = p_ord[:cut]

        out = np.zeros_like(p)
        out[order] = p_ord / np.sum(p_ord)
        return out

    @staticmethod
    def sample_logits(
        logits: np.ndarray,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 0,
        min_p: float = 0.0,
        recent_tokens: list[int] | None = None,
        repeat_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> int:
        if temperature <= 1e-5:
            z = Qwen4MAXDecoder.apply_penalties(
                logits,
                recent_tokens=recent_tokens,
                repeat_penalty=repeat_penalty,
                presence_penalty=presence_penalty,
            )
            return int(np.argmax(z))
        probs = Qwen4MAXDecoder._logits_to_probs(
            logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            recent_tokens=recent_tokens,
            repeat_penalty=repeat_penalty,
            presence_penalty=presence_penalty,
        )
        r = rng if rng is not None else np.random.default_rng()
        return int(r.choice(len(probs), p=probs))

    def _mtp_draft_k(
        self,
        first_tok: int,
        k_draft: int = 2,
        temperature: float = 0.0,
        top_p: float = 0.95,
        rng: np.random.Generator | None = None,
        top_k: int = 0,
        min_p: float = 0.0,
        recent_tokens: list[int] | None = None,
        repeat_penalty: float = 1.0,
        presence_penalty: float = 0.0,
    ) -> tuple[list[int], list[np.ndarray | None]]:
        """Draft k_draft candidate tokens using Layer-40 MTP (greedy OR stochastic w/ exact q_probs!)."""
        self._ensure_kv_capacity(self.pos + k_draft + 2)
        drafts: list[int] = []
        q_probs: list[np.ndarray | None] = []
        rec = list(recent_tokens[-256:]) if recent_tokens else []
        cur_tok = first_tok
        cur_h = self.mtp_pending_h
        p = self.pos
        stochastic = temperature > 1e-5
        for step_i in range(k_draft):
            e_b = self._to_bf16(self.loader.lookup_token_embd([cur_tok]))
            cur_h, logits_b = self.mtp_draft_model.execute(
                e_b, cur_h, *self._qsa_args(None), self._pos_buf(p + step_i),
                *self.mtp_draft_weights,
            )
            logits_np = np.from_dlpack(logits_b.to(self.cpu_dev))[0]
            if not stochastic:
                z = self.apply_penalties(logits_np, rec, repeat_penalty, presence_penalty)
                d_tok = int(np.argmax(z))
                q_probs.append(None)
            else:
                qp = self._logits_to_probs(
                    logits_np, temperature, top_p,
                    top_k=top_k, min_p=min_p,
                    recent_tokens=rec, repeat_penalty=repeat_penalty, presence_penalty=presence_penalty,
                )
                assert rng is not None
                d_tok = int(rng.choice(len(qp), p=qp))
                q_probs.append(qp)
            drafts.append(d_tok)
            rec.append(d_tok)
            cur_tok = d_tok
        return drafts, q_probs

    def _verify_m3(self, tokens_3: list[int]) -> tuple[np.ndarray, Buffer, tuple[Buffer, ...], np.ndarray]:
        """Run 40-layer target model + Q6_K lm_head on 3 tokens simultaneously (fused 4L super-blocks!)."""
        self._ensure_kv_capacity(self.pos + 3)
        e_tok = self.loader.lookup_token_embd(tokens_3)  # [3, 2048]
        e_ple = self.loader.lookup_ple_embd(tokens_3, prev_tokens=self.history_tokens)
        streams = self._to_bf16(np.broadcast_to(e_tok[:, None, :], (3, HC, H)).copy())
        ple_b = self._to_bf16(e_ple)
        pos_b = self._pos_buf(self.pos)

        def _g3(il: int) -> list[Buffer]:
            return [
                self.gdn_conv_states[il], self.gdn_conv_snap0[il], self.gdn_conv_snap1[il],
                self.gdn_ssm_states[il], self.gdn_ssm_snap0[il], self.gdn_ssm_snap1[il],
            ]

        (streams,) = self.gdn_m3_model.execute(streams, *_g3(0), *self.layer_weights_m3[0])
        streams, h0, h1, h2 = self.ple_m3_model.execute(streams, ple_b, self.ple_conv_hist, *self.ple_weights)
        ple_hists: tuple[Buffer, ...] = (h0, h1, h2)
        (streams,) = self.gdn_m3_model.execute(streams, *_g3(1), *self.layer_weights_m3[1])
        (streams,) = self.gdn_m3_model.execute(streams, *_g3(2), *self.layer_weights_m3[2])
        (streams,) = self.attn_m3_model.execute(streams, *self._qsa_args(3), pos_b, *self.layer_weights_m3[3])

        for blk in range(1, N_LAYERS // 4):
            b0 = blk * 4
            (streams,) = self.super_m3_model.execute(
                streams, *_g3(b0), *_g3(b0 + 1), *_g3(b0 + 2),
                *self._qsa_args(b0 + 3), pos_b, *self.super_weights_m3[blk],
            )
        (logits_b,) = self.head_m3_model.execute(streams, *self.head_weights)
        logits_np = np.from_dlpack(logits_b.to(self.cpu_dev)).copy()  # [3, VOCAB]
        return logits_np, streams, ple_hists, e_tok

    def _verify_m4(self, tokens_4: list[int]) -> tuple[np.ndarray, Buffer, tuple[Buffer, ...], np.ndarray]:
        """Optional M=4 verify (requires enable_m4=True)."""
        assert self.enable_m4, "Pass enable_m4=True to use k_draft=3"
        self._ensure_kv_capacity(self.pos + 4)
        e_tok = self.loader.lookup_token_embd(tokens_4)  # [4, 2048]
        e_ple = self.loader.lookup_ple_embd(tokens_4, prev_tokens=self.history_tokens)
        streams = self._to_bf16(np.broadcast_to(e_tok[:, None, :], (4, HC, H)).copy())
        ple_b = self._to_bf16(e_ple)
        pos_b = self._pos_buf(self.pos)

        def _g4(il: int) -> list[Buffer]:
            return [
                self.gdn_conv_states[il], self.gdn_conv_snap0[il], self.gdn_conv_snap1[il], self.gdn_conv_snap2[il],
                self.gdn_ssm_states[il], self.gdn_ssm_snap0[il], self.gdn_ssm_snap1[il], self.gdn_ssm_snap2[il],
            ]

        (streams,) = self.gdn_m4_model.execute(streams, *_g4(0), *self.layer_weights_m4[0])
        streams, h0, h1, h2, h3 = self.ple_m4_model.execute(streams, ple_b, self.ple_conv_hist, *self.ple_weights)
        ple_hists: tuple[Buffer, ...] = (h0, h1, h2, h3)
        (streams,) = self.gdn_m4_model.execute(streams, *_g4(1), *self.layer_weights_m4[1])
        (streams,) = self.gdn_m4_model.execute(streams, *_g4(2), *self.layer_weights_m4[2])
        (streams,) = self.attn_m4_model.execute(streams, *self._qsa_args(3), pos_b, *self.layer_weights_m4[3])

        for blk in range(1, N_LAYERS // 4):
            b0 = blk * 4
            (streams,) = self.super_m4_model.execute(
                streams, *_g4(b0), *_g4(b0 + 1), *_g4(b0 + 2),
                *self._qsa_args(b0 + 3), pos_b, *self.super_weights_m4[blk],
            )
        (logits_b,) = self.head_m4_model.execute(streams, *self.head_weights)
        logits_np = np.from_dlpack(logits_b.to(self.cpu_dev)).copy()  # [4, VOCAB]
        return logits_np, streams, ple_hists, e_tok

    def mtp_step_cycle(
        self,
        cur_tok: int,
        temperature: float = 0.0,
        top_p: float = 0.95,
        rng: np.random.Generator | None = None,
        k_draft: int = 2,
        top_k: int = 0,
        min_p: float = 0.0,
        recent_tokens: list[int] | None = None,
        repeat_penalty: float = 1.0,
        presence_penalty: float = 0.0,
    ) -> tuple[list[int], int]:
        """Run ONE Layer-40 MTP draft-k + verify-(k+1) cycle (k_draft=2 or 3, greedy OR stochastic!).
        Returns (emitted_tokens [1..k+1], n_drafts_accepted [0..k]).
        """
        assert k_draft in (2, 3), f"k_draft must be 2 or 3, got {k_draft}"
        M = k_draft + 1
        stochastic = temperature > 1e-5
        if stochastic and rng is None:
            rng = np.random.default_rng()

        # 1) Draft k_draft tokens with Layer-40 MTP
        drafts, q_probs = self._mtp_draft_k(
            cur_tok, k_draft=k_draft, temperature=temperature, top_p=top_p, rng=rng,
            top_k=top_k, min_p=min_p, recent_tokens=recent_tokens,
            repeat_penalty=repeat_penalty, presence_penalty=presence_penalty,
        )
        verify_toks = [cur_tok] + drafts

        # 2) Verify all M = k_draft + 1 tokens in ONE target forward pass!
        p0 = self.pos
        if M == 4:
            logits_m, streams_m, ple_hists, e_tok_m = self._verify_m4(verify_toks)
        else:
            logits_m, streams_m, ple_hists, e_tok_m = self._verify_m3(verify_toks)

        # 3) Exact acceptance loop (greedy argmax OR Leviathan/Chen rejection sampling!)
        emitted: list[int] = []
        n_acc = 0
        rec = list(recent_tokens[-256:]) if recent_tokens else []
        if not stochastic:
            for j in range(k_draft):
                yj = int(np.argmax(self.apply_penalties(logits_m[j], rec, repeat_penalty, presence_penalty)))
                if yj == drafts[j]:
                    emitted.append(drafts[j])
                    rec.append(drafts[j])
                    n_acc += 1
                else:
                    emitted.append(yj)
                    rec.append(yj)
                    break
            else:
                emitted.append(int(np.argmax(self.apply_penalties(logits_m[k_draft], rec, repeat_penalty, presence_penalty))))
        else:
            assert rng is not None
            for j in range(k_draft):
                pj = self._logits_to_probs(
                    logits_m[j], temperature, top_p,
                    top_k=top_k, min_p=min_p, recent_tokens=rec,
                    repeat_penalty=repeat_penalty, presence_penalty=presence_penalty,
                )
                qj = q_probs[j]
                assert qj is not None
                dj = drafts[j]
                rj = float(pj[dj]) / max(float(qj[dj]), 1e-12)
                if rng.random() < min(1.0, rj):
                    emitted.append(dj)
                    rec.append(dj)
                    n_acc += 1
                else:
                    res = np.maximum(0.0, pj - qj)
                    rs = float(np.sum(res))
                    dist = (res / rs) if rs > 1e-12 else pj
                    chosen = int(rng.choice(len(dist), p=dist))
                    emitted.append(chosen)
                    rec.append(chosen)
                    break
            else:
                p_last = self._logits_to_probs(
                    logits_m[k_draft], temperature, top_p,
                    top_k=top_k, min_p=min_p, recent_tokens=rec,
                    repeat_penalty=repeat_penalty, presence_penalty=presence_penalty,
                )
                emitted.append(int(rng.choice(len(p_last), p=p_last)))

        # 4) Zero-copy pointer-swap GDN rollback + MTP KV catch-up!
        s_u16 = np.from_dlpack(streams_m.view(DType.uint16, (M, HC, H)).to(self.cpu_dev))

        def _slice_h(k: int) -> Buffer:
            return Buffer.from_dlpack(np.ascontiguousarray(s_u16[k : k + 1])).view(DType.bfloat16, (1, HC, H)).to(self.dev)

        self.history_tokens.extend(verify_toks[: n_acc + 1])
        self.ple_conv_hist = ple_hists[n_acc]
        if n_acc < k_draft:
            conv_snaps = (self.gdn_conv_snap0, self.gdn_conv_snap1, self.gdn_conv_snap2)[n_acc]
            ssm_snaps = (self.gdn_ssm_snap0, self.gdn_ssm_snap1, self.gdn_ssm_snap2)[n_acc]
            for il in range(N_LAYERS):
                if il not in FULL_ATTN_LAYERS:
                    self.gdn_conv_states[il], conv_snaps[il] = conv_snaps[il], self.gdn_conv_states[il]
                    self.gdn_ssm_states[il], ssm_snaps[il] = ssm_snaps[il], self.gdn_ssm_states[il]

        for step_k in range(1, n_acc + 1):
            self.mtp_kv_model.execute(
                self._to_bf16(e_tok_m[step_k : step_k + 1]), _slice_h(step_k - 1),
                *self._qsa_args(None), self._pos_buf(p0 + step_k),
                *self.mtp_base_weights,
            )
        self.pos = p0 + n_acc + 1
        self.mtp_pending_h = _slice_h(n_acc)
        self.mtp_pos = p0 + n_acc + 1
        return emitted, n_acc

    def generate_mtp(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 64,
        eos_ids: set[int] | None = None,
        return_stats: bool = False,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int | None = None,
        k_draft: int = 2,
        use_prefix_cache: bool = False,
    ) -> list[int] | tuple[list[int], dict[str, Any]]:
        """Speculative generation with Layer-40 MTP (k_draft=2 or 3, greedy OR stochastic!)."""
        assert self.enable_mtp, "MTP must be enabled"
        rng = np.random.default_rng(seed)
        stochastic = temperature > 1e-5
        t_pre0 = time.perf_counter()
        if use_prefix_cache:
            logits0, cache_info = self.prefill_cached(prompt_ids, sync_mtp=True)
        else:
            self.reset_state(shrink_kv=False)
            logits0 = self.prefill(prompt_ids, sync_mtp=True)
            cache_info = {
                "hit_type": "disabled",
                "cached_tokens": 0,
                "prefilled_tokens": len(prompt_ids),
                "total_prompt_tokens": len(prompt_ids),
            }
        self.dev.synchronize()
        t_prefill = time.perf_counter() - t_pre0

        if not stochastic:
            first_tok = int(np.argmax(logits0))
        else:
            p0 = self._logits_to_probs(logits0, temperature, top_p)
            first_tok = int(rng.choice(len(p0), p=p0))
        generated = [first_tok]
        if eos_ids and first_tok in eos_ids:
            return (generated, {"prefill_s": t_prefill, "gen_s": 0.0, "draft_acc": 0, "draft_total": 0, **cache_info}) if return_stats else generated

        t_gen0 = time.perf_counter()
        draft_total = 0
        draft_acc = 0
        cycles = 0
        cur_tok = first_tok

        while len(generated) < max_new_tokens and self.pos + k_draft + 2 < self.max_seq:
            rem = max_new_tokens - len(generated)
            if rem <= 1:
                logits = self.step(cur_tok, return_logits=True, sync_mtp=True)
                assert logits is not None
                if not stochastic:
                    nxt = int(np.argmax(logits))
                else:
                    pn = self._logits_to_probs(logits, temperature, top_p)
                    nxt = int(rng.choice(len(pn), p=pn))
                generated.append(nxt)
                break

            use_k = 2 if (rem == 2 and k_draft == 3) else k_draft
            emitted, n_acc = self.mtp_step_cycle(cur_tok, temperature=temperature, top_p=top_p, rng=rng, k_draft=use_k)
            draft_total += use_k
            draft_acc += n_acc
            cycles += 1

            hit_eos = False
            for tok in emitted:
                if len(generated) >= max_new_tokens:
                    break
                generated.append(tok)
                if eos_ids and tok in eos_ids:
                    hit_eos = True
                    break
            if hit_eos:
                break
            cur_tok = emitted[-1]

        self.dev.synchronize()
        t_gen = time.perf_counter() - t_gen0
        if return_stats:
            n_gen_decode = max(1, len(generated) - 1)
            return generated, {
                "prefill_s": t_prefill,
                "prefill_tok_s": cache_info["prefilled_tokens"] / max(1e-6, t_prefill),
                "gen_s": t_gen,
                "decode_tok_s": n_gen_decode / max(1e-6, t_gen),
                "n_generated": len(generated),
                "cycles": cycles,
                "draft_acc": draft_acc,
                "draft_total": draft_total,
                "acc_rate": draft_acc / max(1, draft_total),
                "kv_cap": self.kv_cap,
                **cache_info,
            }
        return generated
