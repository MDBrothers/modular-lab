"""Unit + GPU graph execution tests for Qwen4 Vision Encoder (qwen3vl_merger ViT)."""
from __future__ import annotations

import unittest

import numpy as np
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from PIL import Image

from modular_lab.models.qwen4.vision import (
    LLM_DIM,
    POS_GRID,
    VIT_DIM,
    VIT_FFN,
    build_vit_block_graph,
    build_vit_merger_graph,
    compute_vision_2d_rope,
    preprocess_qwen3vl_image,
    smart_resize_qwen3vl,
)
from modular_lab.quant_utils import f32_to_bf16_u16


class TestVisionViT(unittest.TestCase):
    def test_smart_resize_and_preprocess(self):
        w, h = smart_resize_qwen3vl(384, 384)
        self.assertEqual((w, h), (384, 384))
        w2, h2 = smart_resize_qwen3vl(333, 500)
        self.assertEqual(w2 % 32, 0)
        self.assertEqual(h2 % 32, 0)

        im = Image.new("RGB", (128, 96), (64, 128, 192))
        patches, gh, gw = preprocess_qwen3vl_image(im)
        self.assertEqual((gh, gw), (6, 8))
        self.assertEqual(patches.shape, (48, 3, 16, 16))
        c, s = compute_vision_2d_rope(gh, gw)
        self.assertEqual(c.shape, (48, 36))
        self.assertEqual(s.shape, (48, 36))
        self.assertTrue(np.allclose(c * c + s * s, 1.0, atol=1e-5))

    def test_vit_gpu_graphs_run(self):
        dev = Accelerator()
        cpu_dev = Buffer.from_numpy(np.zeros(1, dtype=np.uint8)).device
        sess = InferenceSession(devices=[dev])
        blk = sess.load(build_vit_block_graph())
        mrg = sess.load(build_vit_merger_graph())

        n_patches = 16  # 4x4 patches -> 2x2 = 4 vis tokens
        rng = np.random.default_rng(0)

        def _bf16(shape):
            u16 = f32_to_bf16_u16((rng.normal(0, 0.02, shape)).astype(np.float32))
            return Buffer.from_dlpack(u16).view(DType.bfloat16, shape).to(dev)

        def _f32(shape, val=0.0):
            arr = np.full(shape, val, dtype=np.float32) if val != 0.0 else np.zeros(shape, dtype=np.float32)
            return Buffer.from_numpy(arr).to(dev)

        x = _bf16((n_patches, VIT_DIM))
        cos_np, sin_np = compute_vision_2d_rope(4, 4)
        cos_b = Buffer.from_numpy(cos_np).to(dev)
        sin_b = Buffer.from_numpy(sin_np).to(dev)

        (x1,) = blk.execute(
            x, cos_b, sin_b,
            _f32((VIT_DIM,), 1.0), _f32((VIT_DIM,)),
            _bf16((VIT_DIM, 3 * VIT_DIM)), _f32((3 * VIT_DIM,)),
            _bf16((VIT_DIM, VIT_DIM)), _f32((VIT_DIM,)),
            _f32((VIT_DIM,), 1.0), _f32((VIT_DIM,)),
            _bf16((VIT_DIM, VIT_FFN)), _f32((VIT_FFN,)),
            _bf16((VIT_FFN, VIT_DIM)), _f32((VIT_DIM,)),
        )
        (vis,) = mrg.execute(
            x1,
            _f32((VIT_DIM,), 1.0), _f32((VIT_DIM,)),
            _bf16((VIT_DIM * 4, VIT_DIM * 4)), _f32((VIT_DIM * 4,)),
            _bf16((VIT_DIM * 4, LLM_DIM)), _f32((LLM_DIM,)),
        )
        arr = np.from_dlpack(vis.to(cpu_dev))
        self.assertEqual(arr.shape, (4, LLM_DIM))
        self.assertTrue(np.all(np.isfinite(arr)))


if __name__ == "__main__":
    unittest.main()
