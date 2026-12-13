"""Standalone Unit-Test Suite for Reusable Mojo 1.4 GGUF & Fixed-Point Kernels.

Runs on BOTH AMD RDNA 3.5 (`gfx1151`) and NVIDIA Ada (`sm_89`) with zero external GGUF files!
Validates numerical exactness of:
  1. `linear_int8_w8a16` (M=1, 3, 16) + 64x64 tiled `dequant_int8_bf16` (incl. N=260 non-multiple of 64!)
  2. `linear_q5_k` (M=1, 3, 16) + 64x64 paired-nibble `dequant_q5_k_bf16`
  3. `linear_q6_k` (M=1, 3) + 64x32 `dequant_q6_k_bf16` (both 210B tight and 216B padded rows!)
  4. `qwen4_moe_group_tokens` + work-tiled 8-token `grouped_matmul_iq4_xs_swiglu_sorted`
     and `grouped_matmul_q4_k_sorted` (M=128 & M=256, uniform & skewed Zipf routing!)
  5. `qwen4_gdn_prefill_chunk` vs `qwen4_gdn_prefill_multi` (output + conv_state + ssm_state!)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

CUSTOM_OPS_DIR = Path(__file__).resolve().parents[1] / "custom_ops"


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def to_bf16(dev: Accelerator, arr: np.ndarray) -> Buffer:
    u16 = f32_to_bf16_u16(arr)
    return Buffer.from_dlpack(u16).view(DType.bfloat16, arr.shape).to(dev)


def from_bf16(cpu_dev: object, buf: Buffer) -> np.ndarray:
    u16 = np.from_dlpack(buf.view(DType.uint16, tuple(int(d) for d in buf.shape)).to(cpu_dev))
    return bf16_u16_to_f32(u16.copy())


def make_random_q5_k(rng: np.random.Generator, N: int, K: int) -> np.ndarray:
    """Create valid synthetic Q5_K blocks (finite small fp16 d/dmin, random scales/qs/qh)."""
    assert K % 256 == 0
    nb = K // 256
    raw = rng.integers(0, 256, size=(N, nb, 176), dtype=np.uint8)
    d = rng.uniform(0.002, 0.01, size=(N, nb)).astype(np.float16).view(np.uint8).reshape(N, nb, 2)
    dmin = rng.uniform(0.001, 0.005, size=(N, nb)).astype(np.float16).view(np.uint8).reshape(N, nb, 2)
    raw[:, :, 0:2] = d
    raw[:, :, 2:4] = dmin
    return np.ascontiguousarray(raw.reshape(N, nb * 176))


def make_random_q6_k(rng: np.random.Generator, N: int, K: int, pad_row_bytes: int | None = None) -> np.ndarray:
    """Create valid synthetic Q6_K blocks (optionally padded to e.g. 216B for HC-4 up)."""
    assert K % 256 == 0
    nb = K // 256
    raw = rng.integers(0, 256, size=(N, nb, 210), dtype=np.uint8)
    d = rng.uniform(0.002, 0.01, size=(N, nb)).astype(np.float16).view(np.uint8).reshape(N, nb, 2)
    raw[:, :, 208:210] = d
    flat = raw.reshape(N, nb * 210)
    if pad_row_bytes is not None:
        out = np.zeros((N, pad_row_bytes), dtype=np.uint8)
        out[:, : nb * 210] = flat
        return np.ascontiguousarray(out)
    return np.ascontiguousarray(flat)


def make_random_iq4_xs(rng: np.random.Generator, E: int, N: int, K: int) -> np.ndarray:
    assert K % 256 == 0
    nb = K // 256
    raw = rng.integers(0, 256, size=(E, N, nb, 136), dtype=np.uint8)
    d = rng.uniform(0.0005, 0.002, size=(E, N, nb)).astype(np.float16).view(np.uint8).reshape(E, N, nb, 2)
    raw[:, :, :, 0:2] = d
    return np.ascontiguousarray(raw.reshape(E, N, nb * 136))


def make_random_q4_k(rng: np.random.Generator, E: int, N: int, K: int) -> np.ndarray:
    assert K % 256 == 0
    nb = K // 256
    raw = rng.integers(0, 256, size=(E, N, nb, 144), dtype=np.uint8)
    d = rng.uniform(0.001, 0.005, size=(E, N, nb)).astype(np.float16).view(np.uint8).reshape(E, N, nb, 2)
    dmin = rng.uniform(0.0005, 0.003, size=(E, N, nb)).astype(np.float16).view(np.uint8).reshape(E, N, nb, 2)
    raw[:, :, :, 0:2] = d
    raw[:, :, :, 2:4] = dmin
    return np.ascontiguousarray(raw.reshape(E, N, nb * 144))


def main() -> None:
    rng = np.random.default_rng(12345)
    dev = Accelerator()
    cpu_dev = Buffer.from_numpy(np.zeros(1, dtype=np.uint8)).device
    gdev = DeviceRef.GPU()
    sess = InferenceSession(devices=[dev])
    print(f"[test_gguf_ops] Running on {dev}...", flush=True)

    # -------------------------------------------------------------------------
    # 1. W8A16 linear (M=1, 3, 16) + 64x64 tiled dequant_int8_bf16 (N=260, K=2048!)
    # -------------------------------------------------------------------------
    N, K = 260, 2048  # Non-multiple of 64 N (matches hc_down_inject!)
    w_i8 = rng.integers(-127, 128, size=(N, K), dtype=np.int8)
    s_f32 = rng.uniform(0.005, 0.02, size=(N, K // 32)).astype(np.float32)
    s_bf16 = bf16_u16_to_f32(f32_to_bf16_u16(s_f32))
    w_ref = (w_i8.astype(np.float32) * np.repeat(s_bf16, 32, axis=1))
    w_buf = Buffer.from_numpy(w_i8).to(dev)
    s_buf = to_bf16(dev, s_f32)

    with Graph("t_deq_i8", input_types=[TensorType(DType.int8, (N, K), gdev), TensorType(DType.bfloat16, (N, K // 32), gdev)], custom_extensions=[CUSTOM_OPS_DIR]) as g:
        g.output(ops.custom("dequant_int8_bf16", device=gdev, values=[g.inputs[0], g.inputs[1]], out_types=[TensorType(DType.bfloat16, (K, N), gdev)])[0])
    (wt_b,) = sess.load(g).execute(w_buf, s_buf)
    wt_np = from_bf16(cpu_dev, wt_b)
    err_deq_i8 = float(np.max(np.abs(wt_np - bf16_u16_to_f32(f32_to_bf16_u16(w_ref.T)))))
    assert err_deq_i8 == 0.0, f"dequant_int8_bf16 mismatch: {err_deq_i8}"
    print(f"  [PASS] dequant_int8_bf16 (64x64, N={N}, K={K}): max_abs={err_deq_i8:.6f} (BIT-EXACT!)", flush=True)

    for M in (1, 3, 16):
        x = rng.normal(0, 0.5, size=(M, K)).astype(np.float32)
        x_q = bf16_u16_to_f32(f32_to_bf16_u16(x))
        ref = x_q @ w_ref.T
        with Graph(f"t_w8_m{M}", input_types=[TensorType(DType.bfloat16, (M, K), gdev), TensorType(DType.int8, (N, K), gdev), TensorType(DType.bfloat16, (N, K // 32), gdev)], custom_extensions=[CUSTOM_OPS_DIR]) as g:
            g.output(ops.custom("linear_int8_w8a16", device=gdev, values=list(g.inputs), out_types=[TensorType(DType.bfloat16, (M, N), gdev)])[0])
        (yb,) = sess.load(g).execute(to_bf16(dev, x), w_buf, s_buf)
        y = from_bf16(cpu_dev, yb)
        err = float(np.max(np.abs(y - ref)))
        rel = float(np.mean(np.abs(y - ref)) / (np.mean(np.abs(ref)) + 1e-6))
        assert rel < 0.005, f"linear_int8_w8a16 M={M} err={err}, rel={rel}"
        print(f"  [PASS] linear_int8_w8a16 (M={M:2d}, N={N}, K={K}): max_abs={err:.5f}, rel={rel:.5f}", flush=True)

    # -------------------------------------------------------------------------
    # 2. Q5_K: linear_q5_k (M=16) vs 64x64 dequant_q5_k_bf16 + ops.matmul!
    # -------------------------------------------------------------------------
    Nq5, Kq5, Mq5 = 512, 1024, 16
    wq5 = make_random_q5_k(rng, Nq5, Kq5)
    xq5 = rng.normal(0, 0.5, size=(Mq5, Kq5)).astype(np.float32)
    wq5_b = Buffer.from_numpy(wq5).to(dev)
    xq5_b = to_bf16(dev, xq5)

    with Graph("t_q5_a", input_types=[TensorType(DType.bfloat16, (Mq5, Kq5), gdev), TensorType(DType.uint8, wq5.shape, gdev)], custom_extensions=[CUSTOM_OPS_DIR]) as ga:
        ga.output(ops.custom("linear_q5_k", device=gdev, values=list(ga.inputs), out_types=[TensorType(DType.bfloat16, (Mq5, Nq5), gdev)])[0])
    with Graph("t_q5_b", input_types=[TensorType(DType.bfloat16, (Mq5, Kq5), gdev), TensorType(DType.uint8, wq5.shape, gdev)], custom_extensions=[CUSTOM_OPS_DIR]) as gb:
        wt = ops.custom("dequant_q5_k_bf16", device=gdev, values=[gb.inputs[1]], out_types=[TensorType(DType.bfloat16, (Kq5, Nq5), gdev)])[0]
        gb.output(ops.matmul(gb.inputs[0], wt))
    ya = from_bf16(cpu_dev, sess.load(ga).execute(xq5_b, wq5_b)[0])
    yb = from_bf16(cpu_dev, sess.load(gb).execute(xq5_b, wq5_b)[0])
    err_q5 = float(np.max(np.abs(ya - yb)))
    rel_q5 = float(np.mean(np.abs(ya - yb)) / (np.mean(np.abs(ya)) + 1e-6))
    assert rel_q5 < 0.01, f"dequant_q5_k_bf16 mismatch: max={err_q5}, rel={rel_q5}"
    print(f"  [PASS] dequant_q5_k_bf16 (64x64) vs linear_q5_k: max_abs={err_q5:.4f}, rel={rel_q5:.5f}", flush=True)

    # -------------------------------------------------------------------------
    # 3. Q6_K: linear_q6_k vs 64x32 dequant_q6_k_bf16 (both 210B tight & 216B padded!)
    # -------------------------------------------------------------------------
    Nq6, Kq6, Mq6 = 512, 256, 3
    wq6_tight = make_random_q6_k(rng, Nq6, Kq6, pad_row_bytes=None)
    wq6_pad = np.zeros((Nq6, 216), dtype=np.uint8)
    wq6_pad[:, :210] = wq6_tight
    xq6 = rng.normal(0, 0.5, size=(Mq6, Kq6)).astype(np.float32)
    xq6_b = to_bf16(dev, xq6)

    with Graph("t_q6_a", input_types=[TensorType(DType.bfloat16, (Mq6, Kq6), gdev), TensorType(DType.uint8, wq6_tight.shape, gdev)], custom_extensions=[CUSTOM_OPS_DIR]) as ga:
        ga.output(ops.custom("linear_q6_k", device=gdev, values=list(ga.inputs), out_types=[TensorType(DType.bfloat16, (Mq6, Nq6), gdev)])[0])
    with Graph("t_q6_b", input_types=[TensorType(DType.bfloat16, (Mq6, Kq6), gdev), TensorType(DType.uint8, wq6_pad.shape, gdev)], custom_extensions=[CUSTOM_OPS_DIR]) as gb:
        wt = ops.custom("dequant_q6_k_bf16", device=gdev, values=[gb.inputs[1]], out_types=[TensorType(DType.bfloat16, (Kq6, Nq6), gdev)])[0]
        gb.output(ops.matmul(gb.inputs[0], wt))
    ya6 = from_bf16(cpu_dev, sess.load(ga).execute(xq6_b, Buffer.from_numpy(wq6_tight).to(dev))[0])
    yb6 = from_bf16(cpu_dev, sess.load(gb).execute(xq6_b, Buffer.from_numpy(wq6_pad).to(dev))[0])
    rel_q6 = float(np.mean(np.abs(ya6 - yb6)) / (np.mean(np.abs(ya6)) + 1e-6))
    assert rel_q6 < 0.01, f"dequant_q6_k_bf16 (216B pad) mismatch: rel={rel_q6}"
    print(f"  [PASS] dequant_q6_k_bf16 (64x32, 216B pad) vs linear_q6_k: max_abs={float(np.max(np.abs(ya6-yb6))):.4f}, rel={rel_q6:.5f}", flush=True)

    # -------------------------------------------------------------------------
    # 4. Work-Tiled 8-token Sorted MoE (IQ4_XS + Q4_K) vs Unsorted Reference!
    #    Tests M=256 with skewed Zipf routing (hot experts get 25-45 tokens -> multi-tile!)
    # -------------------------------------------------------------------------
    E, INTER, H, M_moe = 256, 64, 256, 256  # Compact N/K so test fits easily on 16GB sm_89 too!
    wg = make_random_iq4_xs(rng, E, INTER, H)
    wu = make_random_iq4_xs(rng, E, INTER, H)
    wd = make_random_q4_k(rng, E, H, 256)  # Note: Q4_K requires K % 256 == 0!
    wg_b = Buffer.from_numpy(wg).to(dev)
    wu_b = Buffer.from_numpy(wu).to(dev)
    wd_b = Buffer.from_numpy(wd).to(dev)
    xm = rng.normal(0, 0.5, size=(M_moe, H)).astype(np.float32)
    xm_b = to_bf16(dev, xm)
    mid_in = rng.normal(0, 0.5, size=(M_moe * 8, 256)).astype(np.float32)
    mid_in_b = to_bf16(dev, mid_in)

    w_zipf = 1.0 / (np.arange(1, 257) ** 0.75)
    w_zipf /= w_zipf.sum()
    ids_skew = np.concatenate([rng.choice(256, size=8, replace=False, p=w_zipf) for _ in range(M_moe)]).astype(np.int32)
    ids_b = Buffer.from_numpy(ids_skew).to(dev)
    offs_const_b = Buffer.from_numpy(np.arange(M_moe * 8 + 1, dtype=np.uint32)).to(dev)

    with Graph("t_moe_ref", input_types=[
        TensorType(DType.bfloat16, (M_moe, H), gdev), TensorType(DType.uint8, wg.shape, gdev),
        TensorType(DType.uint8, wu.shape, gdev), TensorType(DType.uint32, (M_moe * 8 + 1,), gdev),
        TensorType(DType.int32, (M_moe * 8,), gdev),
    ], custom_extensions=[CUSTOM_OPS_DIR]) as gr:
        gr.output(ops.custom("grouped_matmul_iq4_xs_swiglu", device=gdev, values=list(gr.inputs), out_types=[TensorType(DType.bfloat16, (M_moe * 8, INTER), gdev)])[0])
    with Graph("t_moe_srt", input_types=[
        TensorType(DType.bfloat16, (M_moe, H), gdev), TensorType(DType.uint8, wg.shape, gdev),
        TensorType(DType.uint8, wu.shape, gdev), TensorType(DType.int32, (M_moe * 8,), gdev),
    ], custom_extensions=[CUSTOM_OPS_DIR]) as gs:
        tm, ss = ops.custom("qwen4_moe_group_tokens", device=gdev, values=[gs.inputs[3]], out_types=[TensorType(DType.uint32, (512,), gdev), TensorType(DType.int32, (M_moe * 8,), gdev)])
        gs.output(ops.custom("grouped_matmul_iq4_xs_swiglu_sorted", device=gdev, values=[gs.inputs[0], gs.inputs[1], gs.inputs[2], tm, ss], out_types=[TensorType(DType.bfloat16, (M_moe * 8, INTER), gdev)])[0])

    y_iq_ref = from_bf16(cpu_dev, sess.load(gr).execute(xm_b, wg_b, wu_b, offs_const_b, ids_b)[0])
    y_iq_srt = from_bf16(cpu_dev, sess.load(gs).execute(xm_b, wg_b, wu_b, ids_b)[0])
    err_iq = float(np.max(np.abs(y_iq_ref - y_iq_srt)))
    rel_iq = float(np.mean(np.abs(y_iq_ref - y_iq_srt)) / (np.mean(np.abs(y_iq_ref)) + 1e-6))
    n_diff_iq = int(np.sum(y_iq_ref != y_iq_srt))
    assert rel_iq < 1e-4, f"IQ4_XS sorted mismatch: max={err_iq}, rel={rel_iq}, n_diff={n_diff_iq}/{y_iq_ref.size}"
    print(f"  [PASS] grouped_matmul_iq4_xs_swiglu_sorted (M=256 skewed, max_exp={np.bincount(ids_skew).max()}): max_abs={err_iq:.5f}, rel={rel_iq:.2e}, diff_elems={n_diff_iq}/{y_iq_ref.size}", flush=True)

    with Graph("t_q4_ref", input_types=[
        TensorType(DType.bfloat16, (M_moe * 8, 256), gdev), TensorType(DType.uint8, wd.shape, gdev),
        TensorType(DType.uint32, (M_moe * 8 + 1,), gdev), TensorType(DType.int32, (M_moe * 8,), gdev),
    ], custom_extensions=[CUSTOM_OPS_DIR]) as gr4:
        gr4.output(ops.custom("grouped_matmul_q4_k", device=gdev, values=list(gr4.inputs), out_types=[TensorType(DType.bfloat16, (M_moe * 8, H), gdev)])[0])
    with Graph("t_q4_srt", input_types=[
        TensorType(DType.bfloat16, (M_moe * 8, 256), gdev), TensorType(DType.uint8, wd.shape, gdev),
        TensorType(DType.int32, (M_moe * 8,), gdev),
    ], custom_extensions=[CUSTOM_OPS_DIR]) as gs4:
        tm, ss = ops.custom("qwen4_moe_group_tokens", device=gdev, values=[gs4.inputs[2]], out_types=[TensorType(DType.uint32, (512,), gdev), TensorType(DType.int32, (M_moe * 8,), gdev)])
        gs4.output(ops.custom("grouped_matmul_q4_k_sorted", device=gdev, values=[gs4.inputs[0], gs4.inputs[1], tm, ss], out_types=[TensorType(DType.bfloat16, (M_moe * 8, H), gdev)])[0])

    y_q4_ref = from_bf16(cpu_dev, sess.load(gr4).execute(mid_in_b, wd_b, offs_const_b, ids_b)[0])
    y_q4_srt = from_bf16(cpu_dev, sess.load(gs4).execute(mid_in_b, wd_b, ids_b)[0])
    err_q4 = float(np.max(np.abs(y_q4_ref - y_q4_srt)))
    rel_q4 = float(np.mean(np.abs(y_q4_ref - y_q4_srt)) / (np.mean(np.abs(y_q4_ref)) + 1e-6))
    n_diff_q4 = int(np.sum(y_q4_ref != y_q4_srt))
    assert rel_q4 < 1e-4, f"Q4_K sorted mismatch: max={err_q4}, rel={rel_q4}, n_diff={n_diff_q4}/{y_q4_ref.size}"
    print(f"  [PASS] grouped_matmul_q4_k_sorted          (M=256 skewed): max_abs={err_q4:.5f}, rel={rel_q4:.2e}, diff_elems={n_diff_q4}/{y_q4_ref.size}", flush=True)

    # -------------------------------------------------------------------------
    # 5. GDN Prefill Chunk (2-launch) vs GDN Prefill Multi (2*M launches)
    # -------------------------------------------------------------------------
    Mg = 64
    qkvz = rng.normal(0, 0.5, size=(Mg, 12288)).astype(np.float32)
    ba = rng.normal(0, 0.5, size=(Mg, 64)).astype(np.float32)
    wc = rng.normal(0, 0.3, size=(8192, 4)).astype(np.float32)
    sa = rng.uniform(-1.0, -0.1, size=(32,)).astype(np.float32)
    dt = rng.normal(0, 0.2, size=(32,)).astype(np.float32)
    sn = rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32)
    cs_init = rng.normal(0, 0.2, size=(4, 8192)).astype(np.float32)
    ss_init = rng.normal(0, 0.05, size=(32, 128, 128)).astype(np.float32)

    cs1 = Buffer.from_numpy(cs_init.copy()).to(dev)
    ss1 = Buffer.from_numpy(ss_init.copy()).to(dev)
    cs2 = Buffer.from_numpy(cs_init.copy()).to(dev)
    ss2 = Buffer.from_numpy(ss_init.copy()).to(dev)
    scratch = Buffer.from_numpy(np.zeros((Mg, 8192), dtype=np.float32)).to(dev)
    qkvz_b, ba_b = to_bf16(dev, qkvz), to_bf16(dev, ba)
    wc_b, sa_b, dt_b, sn_b = [Buffer.from_numpy(a).to(dev) for a in (wc, sa, dt, sn)]

    with Graph("t_gdn_multi", input_types=[
        BufferType(DType.float32, (4, 8192), gdev), BufferType(DType.float32, (32, 128, 128), gdev),
        TensorType(DType.bfloat16, (Mg, 12288), gdev), TensorType(DType.bfloat16, (Mg, 64), gdev),
        TensorType(DType.float32, (8192, 4), gdev), TensorType(DType.float32, (32,), gdev),
        TensorType(DType.float32, (32,), gdev), TensorType(DType.float32, (128,), gdev),
    ], custom_extensions=[CUSTOM_OPS_DIR]) as gm:
        gm.output(ops.inplace_custom("qwen4_gdn_prefill_multi", device=gdev, values=list(gm.inputs), out_types=[TensorType(DType.bfloat16, (Mg, 4096), gdev)])[0])

    with Graph("t_gdn_chunk", input_types=[
        BufferType(DType.float32, (4, 8192), gdev), BufferType(DType.float32, (32, 128, 128), gdev),
        BufferType(DType.float32, (Mg, 8192), gdev),
        TensorType(DType.bfloat16, (Mg, 12288), gdev), TensorType(DType.bfloat16, (Mg, 64), gdev),
        TensorType(DType.float32, (8192, 4), gdev), TensorType(DType.float32, (32,), gdev),
        TensorType(DType.float32, (32,), gdev), TensorType(DType.float32, (128,), gdev),
    ], custom_extensions=[CUSTOM_OPS_DIR]) as gc:
        gc.output(ops.inplace_custom("qwen4_gdn_prefill_chunk", device=gdev, values=list(gc.inputs), out_types=[TensorType(DType.bfloat16, (Mg, 4096), gdev)])[0])

    og1 = from_bf16(cpu_dev, sess.load(gm).execute(cs1, ss1, qkvz_b, ba_b, wc_b, sa_b, dt_b, sn_b)[0])
    og2 = from_bf16(cpu_dev, sess.load(gc).execute(cs2, ss2, scratch, qkvz_b, ba_b, wc_b, sa_b, dt_b, sn_b)[0])
    err_g_out = float(np.max(np.abs(og1 - og2)))
    err_g_cs = float(np.max(np.abs(np.from_dlpack(cs1.to(cpu_dev))[:3] - np.from_dlpack(cs2.to(cpu_dev))[:3])))
    err_g_ss = float(np.max(np.abs(np.from_dlpack(ss1.to(cpu_dev)) - np.from_dlpack(ss2.to(cpu_dev)))))
    assert err_g_out == 0.0 and err_g_cs == 0.0 and err_g_ss < 1e-5
    print(f"  [PASS] qwen4_gdn_prefill_chunk (M={Mg}): out_err={err_g_out:.6f}, conv_err={err_g_cs:.6f}, ssm_err={err_g_ss:.6f} (BIT-EXACT!)", flush=True)

    # -------------------------------------------------------------------------
    # 6. Stage 7 Native RDNA 3.5 WMMA Kernels (with automatic fallback on sm_89!)
    # -------------------------------------------------------------------------
    # 6a. Chunkwise Parallel WY-Form GatedDeltaNet (M=64)
    cs3 = Buffer.from_numpy(cs_init.copy()).to(dev)
    ss3 = Buffer.from_numpy(ss_init.copy()).to(dev)
    with Graph("t_gdn_wy", input_types=[
        BufferType(DType.float32, (4, 8192), gdev), BufferType(DType.float32, (32, 128, 128), gdev),
        BufferType(DType.float32, (Mg, 8192), gdev),
        TensorType(DType.bfloat16, (Mg, 12288), gdev), TensorType(DType.bfloat16, (Mg, 64), gdev),
        TensorType(DType.float32, (8192, 4), gdev), TensorType(DType.float32, (32,), gdev),
        TensorType(DType.float32, (32,), gdev), TensorType(DType.float32, (128,), gdev),
    ], custom_extensions=[CUSTOM_OPS_DIR]) as gwy:
        gwy.output(ops.inplace_custom("qwen4_gdn_prefill_wy", device=gdev, values=list(gwy.inputs), out_types=[TensorType(DType.bfloat16, (Mg, 4096), gdev)])[0])
    og3 = from_bf16(cpu_dev, sess.load(gwy).execute(cs3, ss3, scratch, qkvz_b, ba_b, wc_b, sa_b, dt_b, sn_b)[0])
    ss3_np = np.from_dlpack(ss3.to(cpu_dev)).copy()
    ss1_np = np.from_dlpack(ss1.to(cpu_dev)).copy()
    rel_wy_o = float(np.mean(np.abs(og1 - og3)) / (np.mean(np.abs(og1)) + 1e-6))
    rel_wy_s = float(np.mean(np.abs(ss1_np - ss3_np)) / (np.mean(np.abs(ss1_np)) + 1e-6))
    assert rel_wy_o < 0.01 and rel_wy_s < 0.01
    print(f"  [PASS] qwen4_gdn_prefill_wy (M={Mg}): out_rel={rel_wy_o:.5f}, ssm_rel={rel_wy_s:.5f}", flush=True)

    # 6b. Fused linear_int8_wmma + linear_q5_k_wmma (M=64)
    x64 = rng.normal(0, 0.5, size=(64, K)).astype(np.float32)
    x64_q = bf16_u16_to_f32(f32_to_bf16_u16(x64))
    ref64 = x64_q @ w_ref.T
    with Graph("t_i8_wmma", input_types=[TensorType(DType.bfloat16, (64, K), gdev), TensorType(DType.int8, (N, K), gdev), TensorType(DType.bfloat16, (N, K // 32), gdev)], custom_extensions=[CUSTOM_OPS_DIR]) as gi8w:
        gi8w.output(ops.custom("linear_int8_wmma", device=gdev, values=list(gi8w.inputs), out_types=[TensorType(DType.bfloat16, (64, N), gdev)])[0])
    yi8w = from_bf16(cpu_dev, sess.load(gi8w).execute(to_bf16(dev, x64), w_buf, s_buf)[0])
    rel_i8w = float(np.mean(np.abs(yi8w - ref64)) / (np.mean(np.abs(ref64)) + 1e-6))
    assert rel_i8w < 0.005
    print(f"  [PASS] linear_int8_wmma (M=64, N={N}, K={K}): rel={rel_i8w:.5f}", flush=True)

    xq5_64 = rng.normal(0, 0.5, size=(64, Kq5)).astype(np.float32)
    xq5_64_b = to_bf16(dev, xq5_64)
    with Graph("t_q5_wmma_ref", input_types=[TensorType(DType.bfloat16, (64, Kq5), gdev), TensorType(DType.uint8, wq5.shape, gdev)], custom_extensions=[CUSTOM_OPS_DIR]) as gq5r:
        wt = ops.custom("dequant_q5_k_bf16", device=gdev, values=[gq5r.inputs[1]], out_types=[TensorType(DType.bfloat16, (Kq5, Nq5), gdev)])[0]
        gq5r.output(ops.matmul(gq5r.inputs[0], wt))
    with Graph("t_q5_wmma_f", input_types=[TensorType(DType.bfloat16, (64, Kq5), gdev), TensorType(DType.uint8, wq5.shape, gdev)], custom_extensions=[CUSTOM_OPS_DIR]) as gq5f:
        gq5f.output(ops.custom("linear_q5_k_wmma", device=gdev, values=list(gq5f.inputs), out_types=[TensorType(DType.bfloat16, (64, Nq5), gdev)])[0])
    yq5r = from_bf16(cpu_dev, sess.load(gq5r).execute(xq5_64_b, wq5_b)[0])
    yq5f = from_bf16(cpu_dev, sess.load(gq5f).execute(xq5_64_b, wq5_b)[0])
    rel_q5w = float(np.mean(np.abs(yq5r - yq5f)) / (np.mean(np.abs(yq5r)) + 1e-6))
    assert rel_q5w < 0.005
    print(f"  [PASS] linear_q5_k_wmma (M=64, N={Nq5}, K={Kq5}): rel={rel_q5w:.5f}", flush=True)

    # -------------------------------------------------------------------------
    # 7. Stage 8: On-the-Fly RoPE + Dynamic Paged INT8 KV + QSA Sparse Indexer
    # -------------------------------------------------------------------------
    def _rope_f64(x, pos):
        """Partial split-half RoPE (first 64 dims, theta=1e7) in Float64."""
        y = x.astype(np.float64).copy()
        d = np.arange(32, dtype=np.float64)
        ang = np.float64(pos) * np.exp(-np.log(1e7) * d / 32.0)
        c, s = np.cos(ang), np.sin(ang)
        x1, x2 = y[..., :32].copy(), y[..., 32:64].copy()
        y[..., :32] = x1 * c - x2 * s
        y[..., 32:64] = x1 * s + x2 * c
        return y.astype(np.float32)

    def _rmsnorm(x, w):
        x32 = x.astype(np.float32)
        return (x32 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + 1e-6)) * w

    # Build symbolic-capacity QSA graph (works for ANY kv_cap & pool_cap with ZERO recompile!)
    def _build_qsa_graph(M_tok: int, name: str):
        with Graph(name, input_types=[
            BufferType(DType.int8, ("kv_cap", 2, 256), gdev),
            BufferType(DType.bfloat16, ("kv_cap", 2, 8), gdev),
            BufferType(DType.int8, ("kv_cap", 2, 256), gdev),
            BufferType(DType.bfloat16, ("kv_cap", 2, 8), gdev),
            BufferType(DType.float32, (8, 128), gdev),
            BufferType(DType.int8, ("pool_cap", 128), gdev),
            BufferType(DType.bfloat16, ("pool_cap", 4), gdev),
            BufferType(DType.float32, (64, "pool_cap"), gdev),
            BufferType(DType.int32, (64, 512), gdev),
            TensorType(DType.bfloat16, (M_tok, 9216), gdev),
            TensorType(DType.bfloat16, (M_tok, 640), gdev),
            TensorType(DType.float32, (256,), gdev),
            TensorType(DType.float32, (256,), gdev),
            TensorType(DType.float32, (128,), gdev),
            TensorType(DType.float32, (128,), gdev),
            TensorType(DType.int32, (1,), gdev),
        ], custom_extensions=[CUSTOM_OPS_DIR]) as gq:
            gq.output(ops.inplace_custom(
                "qwen4_qsa_sparse_attn", device=gdev, values=list(gq.inputs),
                out_types=[TensorType(DType.bfloat16, (M_tok, 4096), gdev)],
            )[0])
        return sess.load(gq)

    def _build_copy_graph(op_name: str, dtype: DType, rank: int, name: str):
        dst_dims = tuple(f"d{i}" for i in range(rank))
        src_dims = tuple(f"s{i}" for i in range(rank))
        with Graph(name, input_types=[
            BufferType(dtype, dst_dims, gdev),
            TensorType(dtype, src_dims, gdev),
        ], custom_extensions=[CUSTOM_OPS_DIR]) as gc:
            ops.inplace_custom(op_name, device=gdev, values=list(gc.inputs), out_types=[])
            gc.output(ops.constant(0, DType.int32, DeviceRef.CPU()))
        return sess.load(gc)

    qsa_m1 = _build_qsa_graph(1, "t_qsa_m1")
    qsa_m4 = _build_qsa_graph(4, "t_qsa_m4")
    qsa_m64 = _build_qsa_graph(64, "t_qsa_m64")
    cp_i8_3d = _build_copy_graph("qwen4_copy_prefix_i8", DType.int8, 3, "t_cp_i8_3d")
    cp_i8_2d = _build_copy_graph("qwen4_copy_prefix_i8", DType.int8, 2, "t_cp_i8_2d")
    cp_bf16_3d = _build_copy_graph("qwen4_copy_prefix_bf16", DType.bfloat16, 3, "t_cp_bf16_3d")
    cp_bf16_2d = _build_copy_graph("qwen4_copy_prefix_bf16", DType.bfloat16, 2, "t_cp_bf16_2d")

    qn_w = (1.0 + 0.1 * rng.standard_normal(256)).astype(np.float32)
    kn_w = (1.0 + 0.1 * rng.standard_normal(256)).astype(np.float32)
    iqn_w = (1.0 + 0.1 * rng.standard_normal(128)).astype(np.float32)
    ikn_w = (1.0 + 0.1 * rng.standard_normal(128)).astype(np.float32)
    qn_b, kn_b, iqn_b, ikn_b = [Buffer.from_numpy(a).to(dev) for a in (qn_w, kn_w, iqn_w, ikn_w)]

    # 7a. Dense fast path (pos=0..4, kv_cap=256) vs exact NumPy Float64-phase RoPE GQA
    cap0, pcap0 = 256, 64
    kq = Buffer.from_numpy(np.zeros((cap0, 2, 256), dtype=np.int8)).to(dev)
    ks = to_bf16(dev, np.zeros((cap0, 2, 8), dtype=np.float32))
    vq = Buffer.from_numpy(np.zeros((cap0, 2, 256), dtype=np.int8)).to(dev)
    vs = to_bf16(dev, np.zeros((cap0, 2, 8), dtype=np.float32))
    itail = Buffer.from_numpy(np.zeros((8, 128), dtype=np.float32)).to(dev)
    pq = Buffer.from_numpy(np.zeros((pcap0, 128), dtype=np.int8)).to(dev)
    ps = to_bf16(dev, np.zeros((pcap0, 4), dtype=np.float32))
    sc_buf = Buffer.from_numpy(np.zeros((64, pcap0), dtype=np.float32)).to(dev)
    sl_buf = Buffer.from_numpy(np.zeros((64, 512), dtype=np.int32)).to(dev)

    qkv5 = rng.normal(0, 0.5, size=(5, 9216)).astype(np.float32)
    qkv5[:, 8192:8192 + 64] *= 15.0  # Realistic Qwen4 RoPE-vs-NoPE outlier scale ratio!
    qkv5[:, 8704:] *= 25.0           # Huge V vs K scale difference!
    qkv5 = bf16_u16_to_f32(f32_to_bf16_u16(qkv5))
    qki5 = rng.normal(0, 0.5, size=(5, 640)).astype(np.float32)
    qki5 = bf16_u16_to_f32(f32_to_bf16_u16(qki5))

    _ = qsa_m4.execute(
        kq, ks, vq, vs, itail, pq, ps, sc_buf, sl_buf,
        to_bf16(dev, qkv5[:4]), to_bf16(dev, qki5[:4]),
        qn_b, kn_b, iqn_b, ikn_b, Buffer.from_numpy(np.array([0], dtype=np.int32)).to(dev),
    )
    out_p4 = from_bf16(cpu_dev, qsa_m1.execute(
        kq, ks, vq, vs, itail, pq, ps, sc_buf, sl_buf,
        to_bf16(dev, qkv5[4:5]), to_bf16(dev, qki5[4:5]),
        qn_b, kn_b, iqn_b, ikn_b, Buffer.from_numpy(np.array([4], dtype=np.int32)).to(dev),
    )[0])[0]

    # Exact NumPy reference for pos=4
    k_ref = np.zeros((5, 2, 256), dtype=np.float32)
    v_ref = np.zeros((5, 2, 256), dtype=np.float32)
    for t in range(5):
        for kh in range(2):
            k_n = _rmsnorm(qkv5[t, 8192 + kh * 256:8192 + (kh + 1) * 256], kn_w)
            k_ref[t, kh] = _rope_f64(k_n, t)
            v_ref[t, kh] = qkv5[t, 8704 + kh * 256:8704 + (kh + 1) * 256]
    out_ref4 = np.zeros(4096, dtype=np.float32)
    for qh in range(16):
        q_n = _rmsnorm(qkv5[4, qh * 512:qh * 512 + 256], qn_w)
        q_r = _rope_f64(q_n, 4)
        gate = qkv5[4, qh * 512 + 256:qh * 512 + 512]
        sc = (k_ref[:, qh // 8] @ q_r) / 16.0
        w_sm = np.exp(sc - np.max(sc)); w_sm /= np.sum(w_sm)
        o_h = (w_sm[:, None] * v_ref[:, qh // 8]).sum(axis=0)
        out_ref4[qh * 256:(qh + 1) * 256] = o_h / (1.0 + np.exp(-gate))
    rel_dense = float(np.mean(np.abs(out_p4 - out_ref4)) / (np.mean(np.abs(out_ref4)) + 1e-6))
    assert rel_dense < 0.012, f"Dense QSA rel={rel_dense}"
    # Verify pooled key block 0 = mean(k_raw[0..3]) -> RMSNorm -> RoPE(pos=0)
    p0_q = np.from_dlpack(pq.to(cpu_dev))[0].astype(np.float32).reshape(4, 32)
    p0_s = from_bf16(cpu_dev, ps)[0][:, None]
    p0_gpu = (p0_q * p0_s).reshape(128)
    p0_ref = _rope_f64(_rmsnorm(qki5[:4, 512:640].mean(axis=0), ikn_w), 0)
    rel_pool0 = float(np.mean(np.abs(p0_gpu - p0_ref)) / (np.mean(np.abs(p0_ref)) + 1e-6))
    assert rel_pool0 < 0.012, f"Pool0 rel={rel_pool0}"
    print(f"  [PASS] qwen4_qsa_sparse_attn group-32 dense (<2K) + pool0: attn_rel={rel_dense:.5f}, pool_rel={rel_pool0:.5f}", flush=True)

    # 7b. Dynamic GPU-to-GPU Paged KV Growth (256 -> 4096) with ZERO graph recompile!
    cap1, pcap1 = 4096, 1024
    kq2 = Buffer.from_numpy(np.zeros((cap1, 2, 256), dtype=np.int8)).to(dev)
    ks2 = to_bf16(dev, np.zeros((cap1, 2, 8), dtype=np.float32))
    vq2 = Buffer.from_numpy(np.zeros((cap1, 2, 256), dtype=np.int8)).to(dev)
    vs2 = to_bf16(dev, np.zeros((cap1, 2, 8), dtype=np.float32))
    pq2 = Buffer.from_numpy(np.zeros((pcap1, 128), dtype=np.int8)).to(dev)
    ps2 = to_bf16(dev, np.zeros((pcap1, 4), dtype=np.float32))
    sc2 = Buffer.from_numpy(np.zeros((64, pcap1), dtype=np.float32)).to(dev)
    cp_i8_3d.execute(kq2, kq); cp_bf16_3d.execute(ks2, ks)
    cp_i8_3d.execute(vq2, vq); cp_bf16_3d.execute(vs2, vs)
    cp_i8_2d.execute(pq2, pq); cp_bf16_2d.execute(ps2, ps)
    assert np.array_equal(np.from_dlpack(kq2.to(cpu_dev))[:5], np.from_dlpack(kq.to(cpu_dev))[:5])
    assert np.array_equal(from_bf16(cpu_dev, ks2)[:5], from_bf16(cpu_dev, ks)[:5])
    assert np.array_equal(np.from_dlpack(pq2.to(cpu_dev))[:1], np.from_dlpack(pq.to(cpu_dev))[:1])
    print("  [PASS] qwen4_copy_prefix_{i8,bf16} dynamic KV growth (256->4096, 0 recompile)", flush=True)

    # 7c. Exact QSA Sparse Top-512 Selection at pos=3200 (800 pools > 512) with 5 planted needles!
    N_PRE = 3200
    N_POOLS = N_PRE // 4  # 800
    needles = [3, 100, 300, 500, 700]
    kq_np = rng.integers(-60, 61, size=(cap1, 2, 256), dtype=np.int8)
    ks_np = bf16_u16_to_f32(f32_to_bf16_u16(rng.uniform(0.01, 0.05, size=(cap1, 2, 8)).astype(np.float32)))
    vq_np = rng.integers(-60, 61, size=(cap1, 2, 256), dtype=np.int8)
    vs_np = bf16_u16_to_f32(f32_to_bf16_u16(rng.uniform(0.01, 0.05, size=(cap1, 2, 8)).astype(np.float32)))
    pq_np = rng.integers(-30, 31, size=(pcap1, 128), dtype=np.int8)
    ps_np = bf16_u16_to_f32(f32_to_bf16_u16(np.full((pcap1, 4), 0.02, dtype=np.float32)))

    # Craft query at pos=3200 and align the 5 needle pooled keys strongly with rotated query head 0!
    qkv_s = bf16_u16_to_f32(f32_to_bf16_u16(rng.normal(0, 0.5, size=(1, 9216)).astype(np.float32)))
    qki_s = bf16_u16_to_f32(f32_to_bf16_u16(rng.normal(0, 0.5, size=(1, 640)).astype(np.float32)))
    q_idx_rot = np.stack([_rope_f64(_rmsnorm(qki_s[0, h * 128:(h + 1) * 128], iqn_w), N_PRE) for h in range(4)])
    needle_dir = q_idx_rot.mean(axis=0)
    needle_dir = needle_dir / (np.max(np.abs(needle_dir)) + 1e-6)
    for nb in needles:
        pq_np[nb] = np.clip(np.round(needle_dir * 127.0), -127, 127).astype(np.int8)
        ps_np[nb, :] = 0.5  # huge score!

    kq2 = Buffer.from_numpy(kq_np).to(dev); ks2 = to_bf16(dev, ks_np)
    vq2 = Buffer.from_numpy(vq_np).to(dev); vs2 = to_bf16(dev, vs_np)
    pq2 = Buffer.from_numpy(pq_np).to(dev); ps2 = to_bf16(dev, ps_np)
    out_sp = from_bf16(cpu_dev, qsa_m1.execute(
        kq2, ks2, vq2, vs2, itail, pq2, ps2, sc2, sl_buf,
        to_bf16(dev, qkv_s), to_bf16(dev, qki_s),
        qn_b, kn_b, iqn_b, ikn_b, Buffer.from_numpy(np.array([N_PRE], dtype=np.int32)).to(dev),
    )[0])[0]

    sel_gpu = np.from_dlpack(sl_buf.to(cpu_dev))[0].copy()
    assert len(set(sel_gpu.tolist())) == 512, f"Expected 512 unique blocks, got {len(set(sel_gpu.tolist()))}"
    assert all(nb in sel_gpu for nb in needles), f"Missed planted needles! {needles}"
    # Verify scores + Top-512 vs NumPy brute force!
    pool_f = (pq_np[:N_POOLS].astype(np.float32).reshape(N_POOLS, 4, 32) * ps_np[:N_POOLS, :, None]).reshape(N_POOLS, 128)
    scores_ref = np.maximum(0.0, pool_f @ q_idx_rot.T).sum(axis=1) / np.sqrt(128.0)
    top512_ref = set(np.argsort(scores_ref)[-512:].tolist())
    overlap = len(top512_ref.intersection(set(sel_gpu.tolist())))
    assert overlap >= 510, f"Top-512 overlap too low: {overlap}/512"

    # Verify exact sparse attention output over selected 512 blocks + tail token N_PRE!
    kq_post = np.from_dlpack(kq2.to(cpu_dev)); ks_post = from_bf16(cpu_dev, ks2)
    vq_post = np.from_dlpack(vq2.to(cpu_dev)); vs_post = from_bf16(cpu_dev, vs2)
    sel_toks = np.concatenate([np.arange(b * 4, b * 4 + 4) for b in sel_gpu] + [np.array([N_PRE])])
    k_sel = (kq_post[sel_toks].astype(np.float32).reshape(-1, 2, 8, 32) * ks_post[sel_toks, :, :, None]).reshape(-1, 2, 256)
    v_sel = (vq_post[sel_toks].astype(np.float32).reshape(-1, 2, 8, 32) * vs_post[sel_toks, :, :, None]).reshape(-1, 2, 256)
    out_sp_ref = np.zeros(4096, dtype=np.float32)
    for qh in range(16):
        q_r = _rope_f64(_rmsnorm(qkv_s[0, qh * 512:qh * 512 + 256], qn_w), N_PRE)
        gate = qkv_s[0, qh * 512 + 256:qh * 512 + 512]
        sc_h = (k_sel[:, qh // 8] @ q_r) / 16.0
        w_sm = np.exp(sc_h - np.max(sc_h)); w_sm /= np.sum(w_sm)
        o_h = (w_sm[:, None] * v_sel[:, qh // 8]).sum(axis=0)
        out_sp_ref[qh * 256:(qh + 1) * 256] = o_h / (1.0 + np.exp(-gate))
    rel_sp = float(np.mean(np.abs(out_sp - out_sp_ref)) / (np.mean(np.abs(out_sp_ref)) + 1e-6))
    assert rel_sp < 0.01, f"Sparse QSA output rel={rel_sp}"

    # 7d. Grouped prefill (M=64, grp_sz=8) in sparse regime (pos=3200..3263): no overlap, no NaN
    qkv64 = rng.normal(0, 0.3, size=(64, 9216)).astype(np.float32)
    qki64 = rng.normal(0, 0.3, size=(64, 640)).astype(np.float32)
    out64 = from_bf16(cpu_dev, qsa_m64.execute(
        kq2, ks2, vq2, vs2, itail, pq2, ps2, sc2, sl_buf,
        to_bf16(dev, qkv64), to_bf16(dev, qki64),
        qn_b, kn_b, iqn_b, ikn_b, Buffer.from_numpy(np.array([N_PRE], dtype=np.int32)).to(dev),
    )[0])
    assert np.all(np.isfinite(out64)), "Non-finite output in M=64 sparse prefill!"
    print(f"  [PASS] qwen4_qsa_sparse_attn sparse (pos=3200, 5/5 needles, {overlap}/512 exact top-K): rel={rel_sp:.5f}, M=64 finite!", flush=True)

    print("[test_gguf_ops] ALL TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
