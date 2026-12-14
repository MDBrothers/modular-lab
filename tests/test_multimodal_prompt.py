import base64
import io
import unittest

import numpy as np
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops
from PIL import Image

from modular_lab.layers.fixed_point import CUSTOM_OPS_DIR
from modular_lab.models.qwen4.decoder import (
    ATTN_D,
    ATTN_HKV,
    ATTN_HQ,
    ATTN_QKV,
    IDX_DIM,
    IDX_QK,
    IMAGE_PAD_ID,
    TOP_POOLS,
    _build_mtp_graph,
    _qsa_state_types,
    compute_mrope_positions,
)
from modular_lab.models.qwen4.server import expand_vision_placeholders, extract_ordered_images
from modular_lab.quant_utils import bf16_u16_to_f32, f32_to_bf16_u16


def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x.astype(np.float32) ** 2, axis=-1, keepdims=True)
    return x.astype(np.float32) / np.sqrt(ms + eps) * w.astype(np.float32)


def _imrope_f64(x: np.ndarray, pt: int, ph: int, pw: int) -> np.ndarray:
    out = x.astype(np.float32).copy()
    d_arr = np.arange(32, dtype=np.int32)
    pos = np.where((d_arr % 3 == 1) & (d_arr < 33), ph, np.where((d_arr % 3 == 2) & (d_arr < 30), pw, pt))
    freq = np.exp(d_arr.astype(np.float64) * (-np.log(10_000_000.0) / 32.0))
    ang = pos.astype(np.float64) * freq
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    x1, x2 = out[..., :32].copy(), out[..., 32:64].copy()
    out[..., :32] = x1 * c - x2 * s
    out[..., 32:64] = x1 * s + x2 * c
    return out


class TestMultimodalPrompt(unittest.TestCase):
    def test_compute_mrope_positions_single_and_multi(self):
        # Single non-square image (ph=2, pw=3 -> 6 tokens) surrounded by text
        # pos sequence: text(0), text(1), img(t=2, h=2..3, w=2..4; max=3 -> next=5), text(5), text(6)
        toks = [10, 11] + [IMAGE_PAD_ID] * 6 + [12, 13]
        thw, delta = compute_mrope_positions(toks, [(1, 2, 3)])
        expected = np.array([
            [0, 0, 0],
            [1, 1, 1],
            [2, 2, 2], [2, 2, 3], [2, 2, 4],
            [2, 3, 2], [2, 3, 3], [2, 3, 4],
            [5, 5, 5],
            [6, 6, 6],
        ], dtype=np.int32)
        np.testing.assert_array_equal(thw, expected)
        # linear next pos = 10, actual next pos = 7 => delta = -3 == max(2,3) - 2*3
        self.assertEqual(delta, -3)

        # Two images with start_pos=4
        toks2 = [1] + [IMAGE_PAD_ID] * 4 + [2, 3] + [IMAGE_PAD_ID] * 6 + [4]
        thw2, delta2 = compute_mrope_positions(toks2, [(1, 2, 2), (1, 3, 2)], start_pos=4)
        self.assertEqual(thw2[0].tolist(), [4, 4, 4])
        # img0 at p=5, n_pos=2 -> p=7; text at 7, 8 -> p=9; img1 at p=9, n_pos=3 -> p=12; text at 12 -> next=13
        self.assertEqual(thw2[5].tolist(), [7, 7, 7])
        self.assertEqual(thw2[7].tolist(), [9, 9, 9])
        self.assertEqual(thw2[12].tolist(), [9, 11, 10])
        self.assertEqual(thw2[-1].tolist(), [12, 12, 12])
        self.assertEqual(delta2, (13 - (4 + len(toks2))))

    def test_extract_ordered_images_and_expand(self):
        def _b64(color):
            im = Image.new("RGB", (4, 4), color)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare"},
                    {"type": "image_url", "image_url": {"url": _b64((255, 0, 0))}},
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                    {"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
                ],
            },
            # Out-of-order tool results should follow c1 then c2 (matching format_chat!)
            {"role": "tool", "tool_call_id": "c2", "content": [{"type": "image_url", "image_url": {"url": _b64((0, 0, 255))}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image_url", "image_url": {"url": _b64((0, 255, 0))}}]},
        ]
        imgs = extract_ordered_images(messages)
        self.assertEqual(len(imgs), 3)
        self.assertEqual(imgs[0].getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(imgs[1].getpixel((0, 0)), (0, 255, 0))
        self.assertEqual(imgs[2].getpixel((0, 0)), (0, 0, 255))

        raw = "a<|vision_start|><|image_pad|><|vision_end|>b<|vision_start|><|image_pad|><|vision_end|>"
        exp = expand_vision_placeholders(raw, [(1, 2, 2), (1, 1, 3)])
        self.assertEqual(exp.count("<|image_pad|>"), 7)
        self.assertIn("<|vision_start|>" + "<|image_pad|>" * 4 + "<|vision_end|>b", exp)

    def test_mrope_qsa_gpu_op_and_pos_delta(self):
        dev = Accelerator()
        cpu_dev = Buffer.from_numpy(np.zeros(1, dtype=np.uint8)).device
        sess = InferenceSession(devices=[dev])
        gdev = DeviceRef.GPU()
        qsa_t = _qsa_state_types()

        def _bf16(arr):
            return Buffer.from_dlpack(f32_to_bf16_u16(arr)).view(DType.bfloat16, arr.shape).to(dev)

        def _from_bf16(buf):
            return bf16_u16_to_f32(np.from_dlpack(buf.view(DType.uint16, buf.shape).to(cpu_dev)))

        with Graph(
            "test_mrope_op_m8",
            input_types=qsa_t
            + [
                TensorType(DType.bfloat16, (8, ATTN_QKV), gdev),
                TensorType(DType.bfloat16, (8, IDX_QK), gdev),
                TensorType(DType.float32, (ATTN_D,), gdev),
                TensorType(DType.float32, (ATTN_D,), gdev),
                TensorType(DType.float32, (IDX_DIM,), gdev),
                TensorType(DType.float32, (IDX_DIM,), gdev),
                TensorType(DType.int32, ("p_len",), gdev),
                TensorType(DType.int32, (8, 3), gdev),
            ],
            custom_extensions=[CUSTOM_OPS_DIR],
        ) as g:
            inp = list(g.inputs)
            out = ops.inplace_custom(
                "qwen4_qsa_sparse_attn_mrope",
                device=gdev,
                values=inp,
                out_types=[TensorType(DType.bfloat16, (8, ATTN_HQ * ATTN_D), gdev)],
            )[0]
            g.output(out)
        mrope_m = sess.load(g)

        with Graph(
            "test_qsa_delta_m1",
            input_types=qsa_t
            + [
                TensorType(DType.bfloat16, (1, ATTN_QKV), gdev),
                TensorType(DType.bfloat16, (1, IDX_QK), gdev),
                TensorType(DType.float32, (ATTN_D,), gdev),
                TensorType(DType.float32, (ATTN_D,), gdev),
                TensorType(DType.float32, (IDX_DIM,), gdev),
                TensorType(DType.float32, (IDX_DIM,), gdev),
                TensorType(DType.int32, ("p_len",), gdev),
            ],
            custom_extensions=[CUSTOM_OPS_DIR],
        ) as g2:
            inp = list(g2.inputs)
            out2 = ops.inplace_custom(
                "qwen4_qsa_sparse_attn",
                device=gdev,
                values=inp,
                out_types=[TensorType(DType.bfloat16, (1, ATTN_HQ * ATTN_D), gdev)],
            )[0]
            g2.output(out2)
        text_delta_m = sess.load(g2)

        # Also compile _build_mtp_graph(emit_logits=False, mrope=True) to ensure full graph compiles cleanly
        mtp_mrope_g = _build_mtp_graph(emit_logits=False, mrope=True)
        self.assertIn("mrope", mtp_mrope_g.name)
        _ = sess.load(mtp_mrope_g)

        rng = np.random.default_rng(7)
        cap, pcap = 64, 16
        kq = Buffer.from_numpy(np.zeros((cap, ATTN_HKV, ATTN_D), dtype=np.int8)).to(dev)
        ks = _bf16(np.zeros((cap, ATTN_HKV, ATTN_D // 32), dtype=np.float32))
        vq = Buffer.from_numpy(np.zeros((cap, ATTN_HKV, ATTN_D), dtype=np.int8)).to(dev)
        vs = _bf16(np.zeros((cap, ATTN_HKV, ATTN_D // 32), dtype=np.float32))
        tail = Buffer.from_numpy(np.zeros((8, IDX_DIM), dtype=np.float32)).to(dev)
        pq = Buffer.from_numpy(np.zeros((pcap, IDX_DIM), dtype=np.int8)).to(dev)
        ps = _bf16(np.zeros((pcap, IDX_DIM // 32), dtype=np.float32))
        sc = Buffer.from_numpy(np.zeros((64, pcap), dtype=np.float32)).to(dev)
        sl = Buffer.from_numpy(np.zeros((64, TOP_POOLS), dtype=np.int32)).to(dev)

        qn_w = rng.uniform(0.5, 1.5, size=(ATTN_D,)).astype(np.float32)
        kn_w = rng.uniform(0.5, 1.5, size=(ATTN_D,)).astype(np.float32)
        iqn_w = rng.uniform(0.5, 1.5, size=(IDX_DIM,)).astype(np.float32)
        ikn_w = rng.uniform(0.5, 1.5, size=(IDX_DIM,)).astype(np.float32)
        qn_b, kn_b = Buffer.from_numpy(qn_w).to(dev), Buffer.from_numpy(kn_w).to(dev)
        iqn_b, ikn_b = Buffer.from_numpy(iqn_w).to(dev), Buffer.from_numpy(ikn_w).to(dev)

        # 8 tokens: text(0), 6 image pads (2x3 at t=1,h=1..2,w=1..3 -> next=4), text(4); delta = -3
        toks = [10] + [IMAGE_PAD_ID] * 6 + [11]
        thw_np, delta = compute_mrope_positions(toks, [(1, 2, 3)])
        qkv8 = bf16_u16_to_f32(f32_to_bf16_u16(rng.normal(0, 0.3, size=(8, ATTN_QKV)).astype(np.float32)))
        qki8 = bf16_u16_to_f32(f32_to_bf16_u16(rng.normal(0, 0.3, size=(8, IDX_QK)).astype(np.float32)))
        out8 = _from_bf16(
            mrope_m.execute(
                kq, ks, vq, vs, tail, pq, ps, sc, sl,
                _bf16(qkv8), _bf16(qki8), qn_b, kn_b, iqn_b, ikn_b,
                Buffer.from_numpy(np.array([0], dtype=np.int32)).to(dev),
                Buffer.from_numpy(thw_np).to(dev),
            )[0]
        )

        # Decode token 8 at p=8 with pos_delta=-3 (rope_pos=5) vs reference using IMRoPE
        qkv1 = bf16_u16_to_f32(f32_to_bf16_u16(rng.normal(0, 0.3, size=(1, ATTN_QKV)).astype(np.float32)))
        qki1 = bf16_u16_to_f32(f32_to_bf16_u16(rng.normal(0, 0.3, size=(1, IDX_QK)).astype(np.float32)))
        out1 = _from_bf16(
            text_delta_m.execute(
                kq, ks, vq, vs, tail, pq, ps, sc, sl,
                _bf16(qkv1), _bf16(qki1), qn_b, kn_b, iqn_b, ikn_b,
                Buffer.from_numpy(np.array([8, delta], dtype=np.int32)).to(dev),
            )[0]
        )[0]

        kq_post = np.from_dlpack(kq.to(cpu_dev))
        ks_post = _from_bf16(ks)
        vq_post = np.from_dlpack(vq.to(cpu_dev))
        vs_post = _from_bf16(vs)
        k_ref = (kq_post[:9].astype(np.float32).reshape(9, 2, 8, 32) * ks_post[:9, :, :, None]).reshape(9, 2, 256)
        v_ref = (vq_post[:9].astype(np.float32).reshape(9, 2, 8, 32) * vs_post[:9, :, :, None]).reshape(9, 2, 256)

        out1_ref = np.zeros(4096, dtype=np.float32)
        rope_t8 = 8 + delta
        for qh in range(16):
            q_r = _imrope_f64(_rmsnorm(qkv1[0, qh * 512 : qh * 512 + 256], qn_w), rope_t8, rope_t8, rope_t8)
            gate = qkv1[0, qh * 512 + 256 : qh * 512 + 512]
            sc_h = (k_ref[:, qh // 8] @ q_r) / 16.0
            w_sm = np.exp(sc_h - np.max(sc_h))
            w_sm /= np.sum(w_sm)
            o_h = (w_sm[:, None] * v_ref[:, qh // 8]).sum(axis=0)
            out1_ref[qh * 256 : (qh + 1) * 256] = o_h / (1.0 + np.exp(-gate))

        rel = float(np.mean(np.abs(out1 - out1_ref)) / (np.mean(np.abs(out1_ref)) + 1e-6))
        self.assertTrue(np.all(np.isfinite(out8)))
        self.assertLess(rel, 0.01)


if __name__ == "__main__":
    unittest.main()
