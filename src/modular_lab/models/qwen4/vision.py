"""Qwen4 Vision Encoder (qwen3vl_merger 27-layer ViT) on Modular MAX GPU from mmproj-BF16.gguf."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from gguf import GGUFReader  # type: ignore
from max.driver import Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops
from PIL import Image

from ...quant_utils import f32_to_bf16_u16

VIT_LAYERS = 27
VIT_DIM = 1152
VIT_HEADS = 16
VIT_HEAD_DIM = 72
VIT_FFN = 4304
VIT_PATCH = 16
VIT_MERGE = 2
VIT_ROPE_THETA = 10000.0
VIT_EPS = 1e-6
LLM_DIM = 2048
POS_GRID = 48  # v.position_embd.weight is 48x48 = 2304


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def _tensor_to_f32(t: Any) -> np.ndarray:
    if int(t.tensor_type) == 0:  # F32
        return np.array(t.data, dtype=np.float32, copy=True)
    if int(t.tensor_type) == 30:  # BF16
        raw_u16 = t.data.view(np.uint16)
        return _bf16_u16_to_f32(raw_u16)
    raise TypeError(f"Unsupported mmproj tensor type {t.tensor_type} for {t.name}")


def _tensor_to_bf16_u16(t: Any) -> np.ndarray:
    if int(t.tensor_type) == 30:  # BF16 already
        return np.array(t.data.view(np.uint16), dtype=np.uint16, copy=True)
    if int(t.tensor_type) == 0:  # F32 -> BF16
        return f32_to_bf16_u16(np.array(t.data, dtype=np.float32))
    raise TypeError(f"Unsupported mmproj tensor type {t.tensor_type} for {t.name}")


def smart_resize_qwen3vl(
    width: int,
    height: int,
    factor: int = VIT_PATCH * VIT_MERGE,
    min_pixels: int = 8 * 1024,
    max_pixels: int = 46 * 46 * 1024,
) -> tuple[int, int]:
    """Match llama.cpp mtmd_image_preprocessor_qwen3vl::smart_resize."""
    w = float(width)
    h = float(height)
    h_bar = round(h / factor) * factor
    w_bar = round(w / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / float(max_pixels))
        h_bar = math.floor(h / beta / factor) * factor
        w_bar = math.floor(w / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / (h * w))
        h_bar = math.ceil(h * beta / factor) * factor
        w_bar = math.ceil(w * beta / factor) * factor
    return max(factor, int(w_bar)), max(factor, int(h_bar))


def bilinear_resize_pos_emb(pos_grid: np.ndarray, grid_h: int, grid_w: int) -> np.ndarray:
    """Bilinear interpolation (align_corners=True) from [48, 48, C] to [grid_h, grid_w, C]."""
    src_h, src_w, c = pos_grid.shape
    if grid_h == src_h and grid_w == src_w:
        return pos_grid
    ys = np.linspace(0.0, float(src_h - 1), grid_h, dtype=np.float32) if grid_h > 1 else np.zeros(1, dtype=np.float32)
    xs = np.linspace(0.0, float(src_w - 1), grid_w, dtype=np.float32) if grid_w > 1 else np.zeros(1, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]

    top = pos_grid[y0][:, x0] * (1.0 - wx) + pos_grid[y0][:, x1] * wx
    bot = pos_grid[y1][:, x0] * (1.0 - wx) + pos_grid[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def preprocess_qwen3vl_image(
    image: Image.Image,
    min_pixels: int = 8 * 1024,
    max_pixels: int = 46 * 46 * 1024,
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> tuple[np.ndarray, int, int]:
    """Resize RGB image to multiples of 32 and extract spatial-merge-ordered [N_patches, 3, 16, 16] float32 patches."""
    rgb = image.convert("RGB")
    nw, nh = smart_resize_qwen3vl(rgb.width, rgb.height, factor=VIT_PATCH * VIT_MERGE, min_pixels=min_pixels, max_pixels=max_pixels)
    if (nw, nh) != rgb.size:
        rgb = rgb.resize((nw, nh), Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    m = np.asarray(mean, dtype=np.float32)[None, None, :]
    s = np.asarray(std, dtype=np.float32)[None, None, :]
    arr = (arr - m) / s  # [H, W, 3]

    gh, gw = nh // VIT_PATCH, nw // VIT_PATCH
    ph, pw = gh // VIT_MERGE, gw // VIT_MERGE
    # Rearrange into [ph, pw, 2(dy), 2(dx), 3(C), 16(pH), 16(pW)] matching (ty, tx, dy, dx) patch order
    x = arr.reshape(ph, VIT_MERGE, VIT_PATCH, pw, VIT_MERGE, VIT_PATCH, 3)
    x = x.transpose(0, 3, 1, 4, 6, 2, 5)
    patches = np.ascontiguousarray(x.reshape(gh * gw, 3, VIT_PATCH, VIT_PATCH), dtype=np.float32)
    return patches, gh, gw


def compute_vision_2d_rope(gh: int, gw: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute [N_patches, 36] cos and sin tables for 2D NeoX Vision RoPE in spatial-merge order."""
    ph, pw = gh // VIT_MERGE, gw // VIT_MERGE
    n_patches = gh * gw
    ys = np.empty(n_patches, dtype=np.float64)
    xs = np.empty(n_patches, dtype=np.float64)
    ptr = 0
    for ty in range(ph):
        for tx in range(pw):
            for dy in range(VIT_MERGE):
                for dx in range(VIT_MERGE):
                    ys[ptr] = float(ty * VIT_MERGE + dy)
                    xs[ptr] = float(tx * VIT_MERGE + dx)
                    ptr += 1

    half_sect = VIT_HEAD_DIM // 4  # 18
    k = np.arange(half_sect, dtype=np.float64)
    inv_freq = VIT_ROPE_THETA ** (-2.0 * k / float(VIT_HEAD_DIM // 2))  # [18]
    angles_y = ys[:, None] * inv_freq[None, :]  # [N, 18]
    angles_x = xs[:, None] * inv_freq[None, :]  # [N, 18]
    angles = np.concatenate([angles_y, angles_x], axis=1)  # [N, 36]
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _apply_vision_rope(q: TensorValue, cos_b: TensorValue, sin_b: TensorValue) -> TensorValue:
    """NeoX half-split 2D rotation on [N, H, 72] using cos/sin [N, 1, 36]."""
    qf = ops.cast(q, DType.float32)
    q0 = qf[:, :, :36]
    q1 = qf[:, :, 36:]
    r0 = q0 * cos_b - q1 * sin_b
    r1 = q0 * sin_b + q1 * cos_b
    return ops.cast(ops.concat([r0, r1], axis=-1), DType.bfloat16)


def build_vit_block_graph() -> Graph:
    """Single symbolic-N_patches ViT transformer block on GPU (BF16 weights & activations)."""
    dev = DeviceRef.GPU()
    with Graph(
        "qwen4_vit_block",
        input_types=[
            TensorType(DType.bfloat16, ("n_patches", VIT_DIM), dev),     # x
            TensorType(DType.float32, ("n_patches", 36), dev),           # cos
            TensorType(DType.float32, ("n_patches", 36), dev),           # sin
            TensorType(DType.float32, (VIT_DIM,), dev),                  # ln1_w
            TensorType(DType.float32, (VIT_DIM,), dev),                  # ln1_b
            TensorType(DType.bfloat16, (VIT_DIM, 3 * VIT_DIM), dev),     # qkv_w_t
            TensorType(DType.float32, (3 * VIT_DIM,), dev),              # qkv_b
            TensorType(DType.bfloat16, (VIT_DIM, VIT_DIM), dev),         # o_w_t
            TensorType(DType.float32, (VIT_DIM,), dev),                  # o_b
            TensorType(DType.float32, (VIT_DIM,), dev),                  # ln2_w
            TensorType(DType.float32, (VIT_DIM,), dev),                  # ln2_b
            TensorType(DType.bfloat16, (VIT_DIM, VIT_FFN), dev),         # up_w_t
            TensorType(DType.float32, (VIT_FFN,), dev),                  # up_b
            TensorType(DType.bfloat16, (VIT_FFN, VIT_DIM), dev),         # dn_w_t
            TensorType(DType.float32, (VIT_DIM,), dev),                  # dn_b
        ],
    ) as g:
        x, cos, sin, ln1_w, ln1_b, qkv_w_t, qkv_b, o_w_t, o_b, ln2_w, ln2_b, up_w_t, up_b, dn_w_t, dn_b = g.inputs
        n_patches = x.shape[0]
        xf = ops.cast(x, DType.float32)
        xn1 = ops.cast(ops.layer_norm(xf, ln1_w, ln1_b, VIT_EPS), DType.bfloat16)

        qkv = ops.cast(ops.matmul(xn1, qkv_w_t), DType.float32) + qkv_b
        qkv4 = ops.reshape(qkv, (n_patches, 3, VIT_HEADS, VIT_HEAD_DIM))
        q = ops.reshape(qkv4[:, 0, :, :], (n_patches, VIT_HEADS, VIT_HEAD_DIM))
        k = ops.reshape(qkv4[:, 1, :, :], (n_patches, VIT_HEADS, VIT_HEAD_DIM))
        v = ops.cast(ops.reshape(qkv4[:, 2, :, :], (n_patches, VIT_HEADS, VIT_HEAD_DIM)), DType.bfloat16)

        cos_b = ops.reshape(cos, (n_patches, 1, 36))
        sin_b = ops.reshape(sin, (n_patches, 1, 36))
        qr = ops.transpose(_apply_vision_rope(q, cos_b, sin_b), 0, 1)  # [16, N, 72]
        kr = ops.transpose(_apply_vision_rope(k, cos_b, sin_b), 0, 1)  # [16, N, 72]
        vt = ops.transpose(v, 0, 1)                                    # [16, N, 72]

        scores = ops.cast(ops.matmul(qr, ops.transpose(kr, 1, 2)), DType.float32) * (1.0 / math.sqrt(VIT_HEAD_DIM))
        attn = ops.cast(ops.softmax(scores, axis=-1), DType.bfloat16)
        ctx = ops.reshape(ops.transpose(ops.matmul(attn, vt), 0, 1), (n_patches, VIT_DIM))
        x1 = xf + ops.cast(ops.matmul(ctx, o_w_t), DType.float32) + o_b

        xn2 = ops.cast(ops.layer_norm(x1, ln2_w, ln2_b, VIT_EPS), DType.bfloat16)
        up = ops.cast(ops.matmul(xn2, up_w_t), DType.float32) + up_b
        act = ops.cast(ops.gelu(up, approximate="tanh"), DType.bfloat16)
        x2 = x1 + ops.cast(ops.matmul(act, dn_w_t), DType.float32) + dn_b
        g.output(ops.cast(x2, DType.bfloat16))
    return g


def build_vit_merger_graph() -> Graph:
    """Post-LN + 2x2 Spatial Merge + MLP Projector ([n_patches, 1152] -> [n_vis, 2048] float32)."""
    dev = DeviceRef.GPU()
    merge_dim = VIT_DIM * (VIT_MERGE * VIT_MERGE)  # 4608
    with Graph(
        "qwen4_vit_merger",
        input_types=[
            TensorType(DType.bfloat16, ("n_patches", VIT_DIM), dev),
            TensorType(DType.float32, (VIT_DIM,), dev),
            TensorType(DType.float32, (VIT_DIM,), dev),
            TensorType(DType.bfloat16, (merge_dim, merge_dim), dev),
            TensorType(DType.float32, (merge_dim,), dev),
            TensorType(DType.bfloat16, (merge_dim, LLM_DIM), dev),
            TensorType(DType.float32, (LLM_DIM,), dev),
        ],
    ) as g:
        x, post_w, post_b, mm0_w_t, mm0_b, mm2_w_t, mm2_b = g.inputs
        n_vis = x.shape[0] // 4
        xr = x.rebind([n_vis * 4, VIT_DIM])
        xn = ops.layer_norm(ops.cast(xr, DType.float32), post_w, post_b, VIT_EPS)
        merged = ops.cast(ops.reshape(xn, [n_vis, merge_dim]), DType.bfloat16)
        h = ops.cast(ops.matmul(merged, mm0_w_t), DType.float32) + mm0_b
        h_act = ops.cast(ops.gelu(h, approximate="tanh"), DType.bfloat16)
        proj = ops.cast(ops.matmul(h_act, mm2_w_t), DType.float32) + mm2_b
        g.output(proj)
    return g


class Qwen4VisionEncoder:
    """GPU Qwen4 vision encoder loaded directly from mmproj-BF16.gguf."""

    def __init__(self, mmproj_path: str | Path, dev: Any, sess: InferenceSession):
        self.path = Path(mmproj_path)
        self.dev = dev
        self.cpu_dev = Buffer.from_numpy(np.zeros(1, dtype=np.uint8)).device

        self.block_model = sess.load(build_vit_block_graph())
        self.merger_model = sess.load(build_vit_merger_graph())

        reader = GGUFReader(str(self.path))
        tensors = {t.name: t for t in reader.tensors}

        def _kv_mean_std(key: str, default: tuple[float, float, float]) -> tuple[float, float, float]:
            f = reader.fields.get(key)
            if f is None:
                return default
            vals = list(f.contents())
            return (float(vals[0]), float(vals[1]), float(vals[2]))

        self.mean = _kv_mean_std("clip.vision.image_mean", (0.5, 0.5, 0.5))
        self.std = _kv_mean_std("clip.vision.image_std", (0.5, 0.5, 0.5))

        # Combine temporal Conv3D frames (W0 + W1) on CPU for static images -> [768, 1152]
        w0 = _tensor_to_f32(tensors["v.patch_embd.weight"]).reshape(VIT_DIM, 3 * VIT_PATCH * VIT_PATCH)
        w1 = _tensor_to_f32(tensors["v.patch_embd.weight.1"]).reshape(VIT_DIM, 3 * VIT_PATCH * VIT_PATCH)
        self.patch_w_t = np.ascontiguousarray((w0 + w1).T, dtype=np.float32)  # [768, 1152]
        self.patch_b = _tensor_to_f32(tensors["v.patch_embd.bias"]).reshape(VIT_DIM)

        # Learned 48x48 absolute positional embedding on CPU for clean bilinear resize
        self.pos_emb_grid = _tensor_to_f32(tensors["v.position_embd.weight"]).reshape(POS_GRID, POS_GRID, VIT_DIM)

        def _f32_gpu(name: str) -> Buffer:
            return Buffer.from_numpy(np.ascontiguousarray(_tensor_to_f32(tensors[name]), dtype=np.float32)).to(self.dev)

        def _bf16_w_t_gpu(name: str) -> Buffer:
            u16 = _tensor_to_bf16_u16(tensors[name])
            w_t = np.ascontiguousarray(u16.T)
            return Buffer.from_dlpack(w_t).view(DType.bfloat16, w_t.shape).to(self.dev)

        self.block_weights: list[list[Buffer]] = []
        for il in range(VIT_LAYERS):
            p = f"v.blk.{il}"
            self.block_weights.append([
                _f32_gpu(f"{p}.ln1.weight"),
                _f32_gpu(f"{p}.ln1.bias"),
                _bf16_w_t_gpu(f"{p}.attn_qkv.weight"),
                _f32_gpu(f"{p}.attn_qkv.bias"),
                _bf16_w_t_gpu(f"{p}.attn_out.weight"),
                _f32_gpu(f"{p}.attn_out.bias"),
                _f32_gpu(f"{p}.ln2.weight"),
                _f32_gpu(f"{p}.ln2.bias"),
                _bf16_w_t_gpu(f"{p}.ffn_up.weight"),
                _f32_gpu(f"{p}.ffn_up.bias"),
                _bf16_w_t_gpu(f"{p}.ffn_down.weight"),
                _f32_gpu(f"{p}.ffn_down.bias"),
            ])

        self.merger_weights = [
            _f32_gpu("v.post_ln.weight"),
            _f32_gpu("v.post_ln.bias"),
            _bf16_w_t_gpu("mm.0.weight"),
            _f32_gpu("mm.0.bias"),
            _bf16_w_t_gpu("mm.2.weight"),
            _f32_gpu("mm.2.bias"),
        ]

    def encode_image(self, image: Image.Image) -> tuple[np.ndarray, tuple[int, int, int]]:
        """Encode one PIL Image -> (embeddings [N_vis, 2048] float32, grid_thw=(1, grid_h//2, grid_w//2))."""
        patches, gh, gw = preprocess_qwen3vl_image(image, mean=self.mean, std=self.std)
        n_patches = gh * gw
        flat = patches.reshape(n_patches, 3 * VIT_PATCH * VIT_PATCH)
        x_np = flat @ self.patch_w_t + self.patch_b[None, :]

        # Add bilinear-resized 48x48 absolute position embedding in spatial-merge patch order
        pos_grid = bilinear_resize_pos_emb(self.pos_emb_grid, gh, gw)
        ph, pw = gh // VIT_MERGE, gw // VIT_MERGE
        pos_merged = (
            pos_grid.reshape(ph, VIT_MERGE, pw, VIT_MERGE, VIT_DIM)
            .transpose(0, 2, 1, 3, 4)
            .reshape(n_patches, VIT_DIM)
        )
        x_np = x_np + pos_merged

        cos_np, sin_np = compute_vision_2d_rope(gh, gw)
        x_u16 = f32_to_bf16_u16(x_np)
        x_buf = Buffer.from_dlpack(x_u16).view(DType.bfloat16, x_np.shape).to(self.dev)
        cos_buf = Buffer.from_numpy(np.ascontiguousarray(cos_np)).to(self.dev)
        sin_buf = Buffer.from_numpy(np.ascontiguousarray(sin_np)).to(self.dev)

        for bw in self.block_weights:
            (x_buf,) = self.block_model.execute(x_buf, cos_buf, sin_buf, *bw)

        (proj_buf,) = self.merger_model.execute(x_buf, *self.merger_weights)
        emb = np.from_dlpack(proj_buf.to(self.cpu_dev)).copy()  # [N_vis, 2048] float32
        return emb, (1, ph, pw)
