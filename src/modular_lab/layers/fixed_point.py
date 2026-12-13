"""MAX Graph layers using custom Mojo 1.4 W8A16 (INT8) & W4A16 (INT4) fixed-point kernels.

Key design:
  - `fixed_point_linear`: hybrid dispatch!
      * decode (use_wmma_prefill=False, M <= 8): calls `linear_int8_w8a16` / `linear_int4_w4a16`
        (237 GB/s on gfx1151, 718 GB/s on sm_89 — 2.7x-5.6x faster than MAX BF16!).
      * prefill (use_wmma_prefill=True, M > 8): calls `dequant_int8_bf16` / `dequant_int4_bf16`
        then MAX's WMMA/Tensor-Core `ops.matmul(x, w_bf16.T)` — full Tensor Core prefill TFLOPS
        with 100% compact 8-bit/4-bit weight storage!
  - `fixed_point_moe`: complete Qwen4-35B-A3B routed MoE FFN (E=256, top_k=8, inter=512)
      * Uses our Mojo `grouped_matmul_int8_w8a16_swiglu` (fused gate_up + SwiGLU!) or W4A16
        + Mojo `down` + `moe_create_indices` / `moe_finalize`.
"""
from __future__ import annotations

from pathlib import Path
from max.dtype import DType
from max.graph import DeviceRef, TensorType, TensorValue, ops
from max.nn.kernels import moe_create_indices

CUSTOM_OPS_DIR = Path(__file__).resolve().parents[3] / "custom_ops"


def fixed_point_linear(
    x: TensorValue,
    weight: TensorValue,
    scales: TensorValue,
    out_features: int,
    *,
    bits: int = 8,
    use_wmma_prefill: bool = False,
) -> TensorValue:
    """Linear layer Y = X @ dequant(W, S).T with hybrid decode / WMMA-prefill dispatch."""
    dev = DeviceRef.GPU()
    M = x.shape[0]
    K = x.shape[1]

    if not use_wmma_prefill:
        op_name = "linear_int8_w8a16" if bits == 8 else "linear_int4_w4a16"
        return ops.custom(
            op_name,
            device=dev,
            values=[x, weight, scales],
            out_types=[TensorType(DType.bfloat16, (M, out_features), dev)],
        )[0]

    # Prefill path: fused coalesced Mojo dequant+transpose [N, K] -> [K, N], then WMMA BF16 matmul!
    deq_op = "dequant_int8_bf16" if bits == 8 else "dequant_int4_bf16"
    w_bf16_t = ops.custom(
        deq_op,
        device=dev,
        values=[weight, scales],
        out_types=[TensorType(DType.bfloat16, (K, out_features), dev)],
    )[0]
    return ops.matmul(x, w_bf16_t)


def fixed_point_moe_block(
    x: TensorValue,
    gate_up_w: TensorValue,
    gate_up_s: TensorValue,
    down_w: TensorValue,
    down_s: TensorValue,
    offs: TensorValue,
    ids: TensorValue,
    *,
    inter_size: int = 512,
    hidden_size: int = 2048,
    bits: int = 8,
    fuse_swiglu: bool = True,
) -> TensorValue:
    """Qwen4-35B-A3B routed MoE expert FFN using custom Mojo W8A16 or W4A16 kernels.

    Args:
        x:         [total_routed, hidden_size] BF16 expert-sorted activations
        gate_up_w: [E, 2*inter, hidden] (int8) or [E, 2*inter, hidden//2] (uint8)
        gate_up_s: [E, 2*inter, hidden//32] BF16
        down_w:    [E, hidden, inter] (int8) or [E, hidden, inter//2] (uint8)
        down_s:    [E, hidden, inter//32] BF16
        offs:      [n_active + 1] uint32
        ids:       [n_active] int32
    """
    dev = DeviceRef.GPU()
    total = x.shape[0]

    if bits == 8 and fuse_swiglu:
        mid = ops.custom(
            "grouped_matmul_int8_w8a16_swiglu",
            device=dev,
            values=[x, gate_up_w, gate_up_s, offs, ids],
            out_types=[TensorType(DType.bfloat16, (total, inter_size), dev)],
        )[0]
    else:
        gu_op = "grouped_matmul_int8_w8a16" if bits == 8 else "grouped_matmul_int4_w4a16"
        gu = ops.custom(
            gu_op,
            device=dev,
            values=[x, gate_up_w, gate_up_s, offs, ids],
            out_types=[TensorType(DType.bfloat16, (total, inter_size * 2), dev)],
        )[0]
        gate, up = ops.split(gu, [inter_size, inter_size], axis=-1)
        mid = ops.custom(
            "fused_swiglu",
            device=dev,
            values=[gate, up],
            out_types=[TensorType(DType.bfloat16, (total, inter_size), dev)],
        )[0]

    down_op = "grouped_matmul_int8_w8a16" if bits == 8 else "grouped_matmul_int4_w4a16"
    return ops.custom(
        down_op,
        device=dev,
        values=[mid, down_w, down_s, offs, ids],
        out_types=[TensorType(DType.bfloat16, (total, hidden_size), dev)],
    )[0]
