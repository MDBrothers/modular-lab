"""Fast vectorized quantizers for Qwen4-35B-A3B -> Mojo W8A16 (INT8) & W4A16 (INT4) format."""
from __future__ import annotations

import numpy as np


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even-ish fast truncation float32 -> uint16 BF16 bits."""
    u32 = arr.astype(np.float32, copy=False).view(np.uint32)
    # Round to nearest even
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding) >> 16).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def quantize_w8a16_group32(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize float32 [..., K] weight tensor (K % 32 == 0) to W8A16 group-32.

    Returns:
      q_i8:       int8   [..., K]         signed fixed-point in [-127, 127]
      scales_u16: uint16 [..., K // 32]   BF16 scale bits per 32-element group
    """
    orig = w_f32.shape
    K = orig[-1]
    assert K % 32 == 0, f"K={K} must be divisible by 32"
    g = w_f32.astype(np.float32, copy=False).reshape(*orig[:-1], K // 32, 32)
    amax = np.max(np.abs(g), axis=-1, keepdims=True)
    scale = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    # Quantize against BF16-rounded scale so dequant matches GPU exact scale!
    s_u16 = f32_to_bf16_u16(scale[..., 0])
    s_bf16 = bf16_u16_to_f32(s_u16)[..., None]
    q = np.clip(np.rint(g / np.where(s_bf16 > 0, s_bf16, 1.0)), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q.reshape(orig)), np.ascontiguousarray(s_u16)


def quantize_w4a16_group32(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize float32 [..., K] weight tensor (K % 32 == 0) to W4A16 split-16 packed format.

    Returns:
      q_packed:   uint8  [..., K // 2]    split-16 packed nibbles (q + 8)
      scales_u16: uint16 [..., K // 32]   BF16 scale bits per 32-element group
    """
    orig = w_f32.shape
    K = orig[-1]
    assert K % 32 == 0, f"K={K} must be divisible by 32"
    g = w_f32.astype(np.float32, copy=False).reshape(*orig[:-1], K // 32, 32)
    amax = np.max(np.abs(g), axis=-1, keepdims=True)
    scale = np.where(amax > 0.0, amax / 7.0, 1.0).astype(np.float32)
    s_u16 = f32_to_bf16_u16(scale[..., 0])
    s_bf16 = bf16_u16_to_f32(s_u16)[..., None]
    q = np.clip(np.rint(g / np.where(s_bf16 > 0, s_bf16, 1.0)), -8, 7).astype(np.int32)
    u = (q + 8).astype(np.uint8).reshape(*orig[:-1], K // 16, 16)
    packed = (u[..., :8] | (u[..., 8:] << 4)).reshape(*orig[:-1], K // 2)
    return np.ascontiguousarray(packed), np.ascontiguousarray(s_u16)


def dequant_fp8_block128(w_fp8_u8: np.ndarray, scale_inv: np.ndarray) -> np.ndarray:
    """Dequantize Qwen4-FP8 [N, K] (128x128 blockwise E4M3) -> float32 for re-quantizing to W8A16/W4A16."""
    # Convert E4M3 bytes via LUT (exact IEEE-like FP8 E4M3FN)
    lut = _get_e4m3_lut()
    w = lut[w_fp8_u8]
    N, K = w.shape
    # Expand [ceil(N/128), ceil(K/128)] block scales
    s = np.repeat(np.repeat(scale_inv.astype(np.float32), 128, axis=0), 128, axis=1)[:N, :K]
    return w * s


_E4M3_LUT: np.ndarray | None = None


def _get_e4m3_lut() -> np.ndarray:
    global _E4M3_LUT
    if _E4M3_LUT is not None:
        return _E4M3_LUT
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 15 and mant == 7:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    _E4M3_LUT = lut
    return lut
