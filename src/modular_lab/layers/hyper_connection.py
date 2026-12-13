"""Qwen4-35B-A3B 4-stream Low-Rank Hyper-Connection (hc_count=4, hc_lowrank=256).

Matches the checkpoint weight structure observed in Qwen4-35B-A3B:
  - hc_norm.weight               [hidden_size]
  - input_mix_weight_down.weight [hc_lowrank, hc_count * hidden_size]
  - input_mix_weight_up.weight   [hc_count * hc_count + hc_count, hc_lowrank] (or pre/post/res mix)
  - block_inject_weight.weight   [hc_count, hc_lowrank]
"""
from __future__ import annotations

from max.dtype import DType
from max.graph import TensorValue, ops


def rms_norm(x: TensorValue, weight: TensorValue, eps: float = 1e-6) -> TensorValue:
    xf = ops.cast(x, DType.float32)
    var = ops.mean(xf * xf, axis=-1)
    inv = ops.rsqrt(var + eps)
    return ops.cast(xf * inv, x.dtype) * weight


def hc_collapse(streams: TensorValue, pre_weights: TensorValue) -> TensorValue:
    """Collapse [M, HC, H] multi-stream state -> [M, H] sublayer input via pre_weights [M, HC]."""
    # streams: [M, HC, H], pre_weights: [M, HC, 1]
    w = ops.unsqueeze(pre_weights, -1)
    return ops.squeeze(ops.sum(streams * w, axis=1), axis=1)


def hc_inject(
    streams: TensorValue,
    sublayer_out: TensorValue,
    mix_matrix: TensorValue,
    inject_weights: TensorValue,
) -> TensorValue:
    """Mix [M, HC, H] residual streams with mix_matrix [M, HC, HC] and inject sublayer_out [M, H]."""
    # Residual stream mixing: [M, HC, HC] @ [M, HC, H] -> [M, HC, H]
    mixed = ops.matmul(mix_matrix, streams)
    # Sublayer injection: [M, HC, 1] * [M, 1, H] -> [M, HC, H]
    injected = ops.unsqueeze(inject_weights, -1) * ops.unsqueeze(sublayer_out, 1)
    return mixed + injected
