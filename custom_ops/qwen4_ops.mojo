"""Custom Mojo 1.4 Qwen4-35B-A3B fused state & attention kernels.

Ops:
  1. `qwen4_gdn_fused_decode`: ONE fused op replacing 18 MAX ops + 2 MB state copy!
     - In-place conv_state[3, 8192] update + conv1d + silu + L2-norm(Q, K)
     - In-place ssm_state[32, 128, 128] GatedDeltaNet recurrence (beta=sigmoid, g=softplus*ssm_a)
     - Fused RMSNorm(ssm_norm) * sigmoid(z) -> [1, 4096] BF16!
  2. `qwen4_gqa_decode`: fused partial split-half RoPE (64/256, theta=1e7) + in-place KV cache
     + online-softmax GQA (16Q : 2KV, head_dim=256).
"""

from extensibility import Input, MutableInput, Output, Tensor, TileTensorable, register
from max.gpu import barrier, block_idx, lane_id, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from std.math import exp, log, rsqrt
from std.memory import Pointer, stack_allocation


comptime D_HEAD = 128
comptime H_K = 16
comptime H_V = 32
comptime CONV_C = 8192
comptime Z_DIM = 4096
comptime INV_SQRT_D = Float32(0.08838834764831845)  # 1 / sqrt(128)
comptime EPS = Float32(1e-6)

comptime ATTN_HQ = 16
comptime ATTN_HKV = 2
comptime ATTN_D = 256
comptime ROPE_DIM = 64
comptime ROPE_HALF = 32
comptime INV_SQRT_256 = Float32(0.0625)


def _gdn_fused_decode_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    conv_st_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_st_ptr: Pointer[Float32, MutAnyOrigin],
    qkvz_ptr: Pointer[BFloat16, MutAnyOrigin],
    ba_ptr: Pointer[BFloat16, MutAnyOrigin],
    ssm_a_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_dt_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_norm_ptr: Pointer[Float32, MutAnyOrigin],
):
    """Fused GatedDeltaNet single-token decode (Grid=32 heads, Block=128 threads).
    v2: Coalesced transposed state S[h, i, j] (128-byte coalesced lanes across j=0..127!),
        ZERO Pass-1 writes, and zero-copy separate qkvz + ba pointers!
    """
    var h = Int(block_idx.x)   # 0..31 (V-head)
    var j = Int(thread_idx.x)  # 0..127 (head dim / fast coalesced dim in S[h, i, j]!)
    var wid = j >> 5           # 0..3 (4 warps of 32)
    var lane = Int(lane_id())
    var hk = h % H_K           # 0..15 (exact llama.cpp iq1 = iv1 % 16)

    var q_smem = stack_allocation[D_HEAD, Float32, address_space=AddressSpace.shared]()
    var k_smem = stack_allocation[D_HEAD, Float32, address_space=AddressSpace.shared]()
    var red_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()

    var c_q = conv_st_ptr[unsafe_offset=3 * CONV_C + hk * D_HEAD + j]
    var c_k = conv_st_ptr[unsafe_offset=3 * CONV_C + 2048 + hk * D_HEAD + j]
    var v_val = conv_st_ptr[unsafe_offset=3 * CONV_C + 4096 + h * D_HEAD + j]

    # 1) L2 normalize Q[hk] and K[hk] across 128 threads (4 warps)
    var q_sq = warp.sum(c_q * c_q)
    if lane == 0:
        red_smem[unsafe_offset=wid] = q_sq
    barrier()
    var q_inv = rsqrt(
        red_smem[unsafe_offset=0] + red_smem[unsafe_offset=1]
        + red_smem[unsafe_offset=2] + red_smem[unsafe_offset=3] + EPS
    )
    q_smem[unsafe_offset=j] = c_q * q_inv
    barrier()

    var k_sq = warp.sum(c_k * c_k)
    if lane == 0:
        red_smem[unsafe_offset=wid] = k_sq
    barrier()
    var k_inv = rsqrt(
        red_smem[unsafe_offset=0] + red_smem[unsafe_offset=1]
        + red_smem[unsafe_offset=2] + red_smem[unsafe_offset=3] + EPS
    )
    k_smem[unsafe_offset=j] = c_k * k_inv
    barrier()

    # 2) beta = sigmoid(ba[h]), g = exp(softplus(ba[32+h] + dt[h]) * ssm_a[h])
    var beta_raw = Float32(ba_ptr[unsafe_offset=h])
    var alpha_raw = Float32(ba_ptr[unsafe_offset=32 + h])
    var beta_val = Float32(1.0) / (Float32(1.0) + exp(-beta_raw))
    var ab = alpha_raw + ssm_dt_ptr[unsafe_offset=h]
    var abs_ab = ab if ab >= Float32(0.0) else -ab
    var max_ab = ab if ab >= Float32(0.0) else Float32(0.0)
    var softplus = max_ab + log(Float32(1.0) + exp(-abs_ab))
    var g_val = exp(softplus * ssm_a_ptr[unsafe_offset=h])

    # 3) Coalesced + head-swizzled GatedDeltaNet recurrence on transposed state S[h, i, j]:
    #    Swizzle i_start = (h & 31) * 4 to break 64KB power-of-2 DRAM/L2 channel camping!
    var base = h * (D_HEAD * D_HEAD) + j
    var i_start = (h & 31) * 4
    var dot_sk = Float32(0.0)
    var it = 0
    while it < 32:
        var i = (i_start + it * 4) & 127
        var kv = k_smem.unsafe_load[width=4, alignment=16](i)
        var off0 = base + i * D_HEAD
        var s0 = ssm_st_ptr[unsafe_offset=off0]
        var s1 = ssm_st_ptr[unsafe_offset=off0 + D_HEAD]
        var s2 = ssm_st_ptr[unsafe_offset=off0 + 2 * D_HEAD]
        var s3 = ssm_st_ptr[unsafe_offset=off0 + 3 * D_HEAD]
        dot_sk += s0 * kv[0] + s1 * kv[1] + s2 * kv[2] + s3 * kv[3]
        it += 1

    var delta = (v_val - dot_sk * g_val) * beta_val

    #    Pass 2 (L2-hot read + single coalesced write!): S_new = S*g + k*delta; dot_sq = sum_i S_new*q[i]
    var dot_sq = Float32(0.0)
    it = 0
    while it < 32:
        var i = (i_start + it * 4) & 127
        var kv = k_smem.unsafe_load[width=4, alignment=16](i)
        var qv = q_smem.unsafe_load[width=4, alignment=16](i)
        var off0 = base + i * D_HEAD
        var off1 = off0 + D_HEAD
        var off2 = off1 + D_HEAD
        var off3 = off2 + D_HEAD
        var s0 = ssm_st_ptr[unsafe_offset=off0] * g_val + kv[0] * delta
        var s1 = ssm_st_ptr[unsafe_offset=off1] * g_val + kv[1] * delta
        var s2 = ssm_st_ptr[unsafe_offset=off2] * g_val + kv[2] * delta
        var s3 = ssm_st_ptr[unsafe_offset=off3] * g_val + kv[3] * delta
        ssm_st_ptr[unsafe_offset=off0] = s0
        ssm_st_ptr[unsafe_offset=off1] = s1
        ssm_st_ptr[unsafe_offset=off2] = s2
        ssm_st_ptr[unsafe_offset=off3] = s3
        dot_sq += s0 * qv[0] + s1 * qv[1] + s2 * qv[2] + s3 * qv[3]
        it += 1

    var raw_o = dot_sq * INV_SQRT_D

    # 4) Fused gated RMSNorm: rms_norm(raw_o, ssm_norm) * sigmoid(z[h, j])
    var o_sq = warp.sum(raw_o * raw_o)
    if lane == 0:
        red_smem[unsafe_offset=wid] = o_sq
    barrier()
    var mean_sq = (
        red_smem[unsafe_offset=0] + red_smem[unsafe_offset=1]
        + red_smem[unsafe_offset=2] + red_smem[unsafe_offset=3]
    ) * Float32(1.0 / 128.0)
    var normed = raw_o * rsqrt(mean_sq + EPS) * ssm_norm_ptr[unsafe_offset=j]
    var z_raw = Float32(qkvz_ptr[unsafe_offset=8192 + h * D_HEAD + j])
    var z_sig = Float32(1.0) / (Float32(1.0) + exp(-z_raw))
    out_ptr[unsafe_offset=h * D_HEAD + j] = BFloat16(normed * z_sig)


def _gdn_conv_update_kernel(
    conv_st_ptr: Pointer[Float32, MutAnyOrigin],
    qkvz_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_conv_ptr: Pointer[Float32, MutAnyOrigin],
):
    """Update conv_st[4, 8192] in-place: rows 0..2 = history, row 3 = silu(conv1d)!"""
    var c = Int(block_idx.x) * 128 + Int(thread_idx.x)  # 0..8191
    var h0 = conv_st_ptr[unsafe_offset=c]
    var h1 = conv_st_ptr[unsafe_offset=CONV_C + c]
    var h2 = conv_st_ptr[unsafe_offset=2 * CONV_C + c]
    var h3 = Float32(qkvz_ptr[unsafe_offset=c])

    var w4 = w_conv_ptr.unsafe_load[width=4, alignment=16](c * 4)
    var conv = h0 * w4[0] + h1 * w4[1] + h2 * w4[2] + h3 * w4[3]
    var conv_silu = conv / (Float32(1.0) + exp(-conv))

    conv_st_ptr[unsafe_offset=c] = h1
    conv_st_ptr[unsafe_offset=CONV_C + c] = h2
    conv_st_ptr[unsafe_offset=2 * CONV_C + c] = h3
    conv_st_ptr[unsafe_offset=3 * CONV_C + c] = conv_silu


def _kv_rope_store_kernel(
    k_cache_ptr: Pointer[BFloat16, MutAnyOrigin],
    v_cache_ptr: Pointer[BFloat16, MutAnyOrigin],
    qkv_all_ptr: Pointer[BFloat16, MutAnyOrigin],
    k_norm_w_ptr: Pointer[Float32, MutAnyOrigin],
    cos_ptr: Pointer[Float32, MutAnyOrigin],
    sin_ptr: Pointer[Float32, MutAnyOrigin],
    pos_ptr: Pointer[Int32, MutAnyOrigin],
):
    """Fused K-RMSNorm + partial split-half RoPE + KV-cache store directly from qkv_all [M, 9216]."""
    var h = Int(block_idx.x)
    var t_idx = Int(block_idx.y)
    var d = Int(thread_idx.x)
    var wid = d >> 5
    var lane = Int(lane_id())
    var pos = Int(pos_ptr[unsafe_offset=0]) + t_idx
    var qkv_base = t_idx * 9216
    var rope_base = t_idx * ROPE_HALF
    var k_smem = stack_allocation[ATTN_D, Float32, address_space=AddressSpace.shared]()
    var red_smem = stack_allocation[8, Float32, address_space=AddressSpace.shared]()

    var k_raw = Float32(qkv_all_ptr[unsafe_offset=qkv_base + 8192 + h * ATTN_D + d])
    var k_sq = warp.sum(k_raw * k_raw)
    if lane == 0:
        red_smem[unsafe_offset=wid] = k_sq
    barrier()
    var sum_sq = Float32(0.0)
    comptime for w in range(8):
        sum_sq += red_smem[unsafe_offset=w]
    var k_normed = Float32(BFloat16(k_raw * rsqrt(sum_sq * Float32(1.0 / 256.0) + EPS) * k_norm_w_ptr[unsafe_offset=d]))
    k_smem[unsafe_offset=d] = k_normed
    barrier()

    var kval = k_normed
    if d < ROPE_HALF:
        var k2 = k_smem[unsafe_offset=d + ROPE_HALF]
        kval = kval * cos_ptr[unsafe_offset=rope_base + d] - k2 * sin_ptr[unsafe_offset=rope_base + d]
    elif d < ROPE_DIM:
        var d0 = d - ROPE_HALF
        var k1 = k_smem[unsafe_offset=d0]
        kval = k1 * sin_ptr[unsafe_offset=rope_base + d0] + kval * cos_ptr[unsafe_offset=rope_base + d0]

    var out_off = (pos * ATTN_HKV + h) * ATTN_D + d
    k_cache_ptr[unsafe_offset=out_off] = BFloat16(kval)
    v_cache_ptr[unsafe_offset=out_off] = qkv_all_ptr[unsafe_offset=qkv_base + 8704 + h * ATTN_D + d]


def _gqa_decode_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    qkv_all_ptr: Pointer[BFloat16, MutAnyOrigin],
    q_norm_w_ptr: Pointer[Float32, MutAnyOrigin],
    k_cache_ptr: Pointer[BFloat16, MutAnyOrigin],
    v_cache_ptr: Pointer[BFloat16, MutAnyOrigin],
    cos_ptr: Pointer[Float32, MutAnyOrigin],
    sin_ptr: Pointer[Float32, MutAnyOrigin],
    pos_ptr: Pointer[Int32, MutAnyOrigin],
):
    """4-warp FlashDecoding GQA (Grid=(16, M), Block=128 = 4 warps/head, 1 single barrier total!).
    - Each warp lane owns 8 dims (32 x 8 = 256) with 128-bit coalesced loads!
    - Zero barriers in Q-RMSNorm, zero barriers in partial RoPE (warp.shuffle_xor),
      and ZERO barriers inside the KV loop (4 warps split t=0..pos strided by 4)!
    - Single 4-warp online-softmax merge at the end + fused sigmoid(gate) -> [M, 4096] BF16!
    """
    var qh = Int(block_idx.x)
    var t_idx = Int(block_idx.y)
    var kvh = qh // (ATTN_HQ // ATTN_HKV)
    var tid = Int(thread_idx.x)   # 0..127
    var wid = tid >> 5            # 0..3 (4 warps split KV timeline!)
    var lane = Int(lane_id())     # 0..31 (lane * 8 .. lane * 8 + 7)
    var d0 = lane * 8
    var pos = Int(pos_ptr[unsafe_offset=0]) + t_idx
    var rope_base = t_idx * ROPE_HALF
    var q_base = t_idx * 9216 + qh * 512

    # Shared memory ONLY for the single 4-warp final merge (4 x 256 f32 + 4 m + 4 l = 4128 bytes)
    var acc_smem = stack_allocation[4 * ATTN_D, Float32, address_space=AddressSpace.shared]()
    var m_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()
    var l_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()

    # 1) Q-RMSNorm (pure warp reduction, ZERO barriers!)
    var q_raw = qkv_all_ptr.unsafe_load[width=8, alignment=16](q_base + d0).cast[DType.float32]()
    var q_w = q_norm_w_ptr.unsafe_load[width=8, alignment=16](d0)
    var q_sum_sq = warp.sum((q_raw * q_raw).reduce_add())
    var q_normed = (q_raw * rsqrt(q_sum_sq * Float32(1.0 / 256.0) + EPS) * q_w).cast[DType.bfloat16]().cast[DType.float32]()

    # 2) Partial split-half RoPE on first 64 dims via warp.shuffle_xor(lane ^ 4) (ZERO barriers!)
    var q_partner = SIMD[DType.float32, 8](0.0)
    comptime for i in range(8):
        q_partner[i] = warp.shuffle_xor(q_normed[i], 4)

    var qval = q_normed
    if lane < 4:
        var c8 = cos_ptr.unsafe_load[width=8, alignment=16](rope_base + d0)
        var s8 = sin_ptr.unsafe_load[width=8, alignment=16](rope_base + d0)
        qval = q_normed * c8 - q_partner * s8
    elif lane < 8:
        var r_off = (lane - 4) * 8
        var c8 = cos_ptr.unsafe_load[width=8, alignment=16](rope_base + r_off)
        var s8 = sin_ptr.unsafe_load[width=8, alignment=16](rope_base + r_off)
        qval = q_partner * s8 + q_normed * c8

    # 3) Split-KV online-softmax loop across 4 warps (ZERO barriers inside the loop!)
    var m_running = Float32(-1e30)
    var l_running = Float32(0.0)
    var acc = SIMD[DType.float32, 8](0.0)

    var t = wid
    while t <= pos:
        var kv_off = (t * ATTN_HKV + kvh) * ATTN_D + d0
        var k8 = k_cache_ptr.unsafe_load[width=8, alignment=16](kv_off).cast[DType.float32]()
        var sc = warp.sum((qval * k8).reduce_add()) * INV_SQRT_256
        var m_new = m_running if m_running >= sc else sc
        var alpha = exp(m_running - m_new)
        var p = exp(sc - m_new)
        var v8 = v_cache_ptr.unsafe_load[width=8, alignment=16](kv_off).cast[DType.float32]()
        acc = acc * alpha + v8 * p
        l_running = l_running * alpha + p
        m_running = m_new
        t += 4

    # 4) Single 4-warp online-softmax merge + fused sigmoid(gate)
    acc_smem.unsafe_store[alignment=16](wid * ATTN_D + d0, acc)
    if lane == 0:
        m_smem[unsafe_offset=wid] = m_running
        l_smem[unsafe_offset=wid] = l_running
    barrier()

    if wid == 0:
        var m0 = m_smem[unsafe_offset=0]
        var m1 = m_smem[unsafe_offset=1]
        var m2 = m_smem[unsafe_offset=2]
        var m3 = m_smem[unsafe_offset=3]
        var m01 = m0 if m0 >= m1 else m1
        var m23 = m2 if m2 >= m3 else m3
        var m_all = m01 if m01 >= m23 else m23

        var l0 = l_smem[unsafe_offset=0]
        var l1 = l_smem[unsafe_offset=1]
        var l2 = l_smem[unsafe_offset=2]
        var l3 = l_smem[unsafe_offset=3]

        var sc0 = exp(m0 - m_all) if l0 > Float32(0.0) else Float32(0.0)
        var sc1 = exp(m1 - m_all) if l1 > Float32(0.0) else Float32(0.0)
        var sc2 = exp(m2 - m_all) if l2 > Float32(0.0) else Float32(0.0)
        var sc3 = exp(m3 - m_all) if l3 > Float32(0.0) else Float32(0.0)

        var l_tot = l0 * sc0 + l1 * sc1 + l2 * sc2 + l3 * sc3
        var a_tot = (
            acc_smem.unsafe_load[width=8, alignment=16](d0) * sc0
            + acc_smem.unsafe_load[width=8, alignment=16](ATTN_D + d0) * sc1
            + acc_smem.unsafe_load[width=8, alignment=16](2 * ATTN_D + d0) * sc2
            + acc_smem.unsafe_load[width=8, alignment=16](3 * ATTN_D + d0) * sc3
        )
        var attn_o = a_tot * (Float32(1.0) / l_tot)
        var gate8 = qkv_all_ptr.unsafe_load[width=8, alignment=16](q_base + ATTN_D + d0).cast[DType.float32]()
        var gated = attn_o / (Float32(1.0) + exp(-gate8))
        out_ptr.unsafe_store[alignment=16](t_idx * (ATTN_HQ * ATTN_D) + qh * ATTN_D + d0, gated.cast[DType.bfloat16]())


def _hc_gate_collapse_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    xn_ptr: Pointer[BFloat16, MutAnyOrigin],
    gate_ptr: Pointer[BFloat16, MutAnyOrigin],
):
    """Fused HC-4 gate & stream mean: out[t, h] = 0.25 * sum_{c=0..3} xn[t, c, h] * sigmoid(gate[t, c, h])."""
    var h = Int(block_idx.x) * 128 + Int(thread_idx.x)
    var t = Int(block_idx.y)
    var t_base = t * 8192
    var acc = Float32(0.0)
    comptime for c in range(4):
        var off = t_base + c * 2048 + h
        var x = Float32(xn_ptr[unsafe_offset=off])
        var g = Float32(gate_ptr[unsafe_offset=off])
        acc += x / (Float32(1.0) + exp(-g))
    out_ptr[unsafe_offset=t * 2048 + h] = BFloat16(acc * Float32(0.25))


def _hc_combine_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    streams_ptr: Pointer[BFloat16, MutAnyOrigin],
    block_out_ptr: Pointer[BFloat16, MutAnyOrigin],
    inject_ptr: Pointer[Float32, MutAnyOrigin],
):
    """Fused HC-4 combine: out[t, c, h] = streams[t, c, h] + 2*sigmoid(inject[t, c]) * block_out[t, h]."""
    var h = Int(block_idx.x) * 128 + Int(thread_idx.x)
    var t = Int(block_idx.y)
    var t_base = t * 8192
    var b = Float32(block_out_ptr[unsafe_offset=t * 2048 + h])
    comptime for c in range(4):
        var off = t_base + c * 2048 + h
        var s = Float32(streams_ptr[unsafe_offset=off])
        var inj = inject_ptr[unsafe_offset=t * 4 + c]
        var w = Float32(2.0) / (Float32(1.0) + exp(-inj))
        out_ptr[unsafe_offset=off] = BFloat16(s + b * w)


@register("qwen4_hc_gate_collapse")
struct Qwen4HCGateCollapse:
    @staticmethod
    def execute[
        O: Output & Tensor & TileTensorable,
        X: Input & Tensor & TileTensorable,
        G: Input & Tensor & TileTensorable,
    ](output: O, xn: X, gate: G, ctx: DeviceContext) raises where (
        O.dtype == DType.bfloat16 and X.dtype == DType.bfloat16 and G.dtype == DType.bfloat16
    ):
        var o_tt = output.to_tile_tensor()
        var x_tt = xn.to_tile_tensor()
        var g_tt = gate.to_tile_tensor()
        var M = Int(o_tt.dim[0]())
        ctx.enqueue_function[_hc_gate_collapse_kernel](
            o_tt.unsafe_ptr(), x_tt.unsafe_ptr(), g_tt.unsafe_ptr(),
            grid_dim=(16, M, 1), block_dim=(128, 1, 1),
        )


@register("qwen4_hc_combine")
struct Qwen4HCCombine:
    @staticmethod
    def execute[
        O: Output & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
        B: Input & Tensor & TileTensorable,
        I: Input & Tensor & TileTensorable,
    ](output: O, streams: S, block_out: B, inject: I, ctx: DeviceContext) raises where (
        O.dtype == DType.bfloat16 and S.dtype == DType.bfloat16 and B.dtype == DType.bfloat16 and I.dtype == DType.float32
    ):
        var o_tt = output.to_tile_tensor()
        var s_tt = streams.to_tile_tensor()
        var b_tt = block_out.to_tile_tensor()
        var i_tt = inject.to_tile_tensor()
        var M = Int(o_tt.dim[0]())
        ctx.enqueue_function[_hc_combine_kernel](
            o_tt.unsafe_ptr(), s_tt.unsafe_ptr(), b_tt.unsafe_ptr(), i_tt.unsafe_ptr(),
            grid_dim=(16, M, 1), block_dim=(128, 1, 1),
        )


@register("qwen4_gdn_fused_decode")
struct Qwen4GDNFusedDecode:
    @staticmethod
    def execute[
        O: Output & Tensor & TileTensorable,
        CS: MutableInput & Tensor & TileTensorable,
        SS: MutableInput & Tensor & TileTensorable,
        Q: Input & Tensor & TileTensorable,
        B: Input & Tensor & TileTensorable,
        WC: Input & Tensor & TileTensorable,
        SA: Input & Tensor & TileTensorable,
        DT: Input & Tensor & TileTensorable,
        SN: Input & Tensor & TileTensorable,
    ](
        output: O,
        conv_state: CS,
        ssm_state: SS,
        qkvz: Q,
        ba: B,
        w_conv: WC,
        ssm_a: SA,
        ssm_dt: DT,
        ssm_norm: SN,
        ctx: DeviceContext,
    ) raises where (
        O.dtype == DType.bfloat16
        and CS.dtype == DType.float32
        and SS.dtype == DType.float32
        and Q.dtype == DType.bfloat16
        and B.dtype == DType.bfloat16
        and WC.dtype == DType.float32
        and SA.dtype == DType.float32
        and DT.dtype == DType.float32
        and SN.dtype == DType.float32
    ):
        var o_tt = output.to_tile_tensor()
        var cs_tt = conv_state.to_tile_tensor()
        var ss_tt = ssm_state.to_tile_tensor()
        var q_tt = qkvz.to_tile_tensor()
        var b_tt = ba.to_tile_tensor()
        var wc_tt = w_conv.to_tile_tensor()
        var sa_tt = ssm_a.to_tile_tensor()
        var dt_tt = ssm_dt.to_tile_tensor()
        var sn_tt = ssm_norm.to_tile_tensor()

        ctx.enqueue_function[_gdn_conv_update_kernel](
            cs_tt.unsafe_ptr(),
            q_tt.unsafe_ptr(),
            wc_tt.unsafe_ptr(),
            grid_dim=(CONV_C // 128, 1, 1),
            block_dim=(128, 1, 1),
        )
        ctx.enqueue_function[_gdn_fused_decode_kernel](
            o_tt.unsafe_ptr(),
            cs_tt.unsafe_ptr(),
            ss_tt.unsafe_ptr(),
            q_tt.unsafe_ptr(),
            b_tt.unsafe_ptr(),
            sa_tt.unsafe_ptr(),
            dt_tt.unsafe_ptr(),
            sn_tt.unsafe_ptr(),
            grid_dim=(H_V, 1, 1),
            block_dim=(D_HEAD, 1, 1),
        )


@register("qwen4_gqa_decode")
struct Qwen4GQADecode:
    @staticmethod
    def execute[
        O: Output & Tensor & TileTensorable,
        KC: MutableInput & Tensor & TileTensorable,
        VC: MutableInput & Tensor & TileTensorable,
        QKV: Input & Tensor & TileTensorable,
        QN: Input & Tensor & TileTensorable,
        KN: Input & Tensor & TileTensorable,
        C: Input & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
        P: Input & Tensor & TileTensorable,
    ](
        output: O,
        k_cache: KC,
        v_cache: VC,
        qkv_all: QKV,
        q_norm_w: QN,
        k_norm_w: KN,
        cos_t: C,
        sin_t: S,
        pos_t: P,
        ctx: DeviceContext,
    ) raises where (
        O.dtype == DType.bfloat16
        and KC.dtype == DType.bfloat16
        and VC.dtype == DType.bfloat16
        and QKV.dtype == DType.bfloat16
        and QN.dtype == DType.float32
        and KN.dtype == DType.float32
        and C.dtype == DType.float32
        and S.dtype == DType.float32
        and P.dtype == DType.int32
    ):
        var o_tt = output.to_tile_tensor()
        var kc_tt = k_cache.to_tile_tensor()
        var vc_tt = v_cache.to_tile_tensor()
        var qkv_tt = qkv_all.to_tile_tensor()
        var qn_tt = q_norm_w.to_tile_tensor()
        var kn_tt = k_norm_w.to_tile_tensor()
        var c_tt = cos_t.to_tile_tensor()
        var s_tt = sin_t.to_tile_tensor()
        var p_tt = pos_t.to_tile_tensor()

        var M = Int(o_tt.dim[0]())
        ctx.enqueue_function[_kv_rope_store_kernel](
            kc_tt.unsafe_ptr(),
            vc_tt.unsafe_ptr(),
            qkv_tt.unsafe_ptr(),
            kn_tt.unsafe_ptr(),
            c_tt.unsafe_ptr(),
            s_tt.unsafe_ptr(),
            p_tt.unsafe_ptr(),
            grid_dim=(ATTN_HKV, M, 1),
            block_dim=(ATTN_D, 1, 1),
        )
        ctx.enqueue_function[_gqa_decode_kernel](
            o_tt.unsafe_ptr(),
            qkv_tt.unsafe_ptr(),
            qn_tt.unsafe_ptr(),
            kc_tt.unsafe_ptr(),
            vc_tt.unsafe_ptr(),
            c_tt.unsafe_ptr(),
            s_tt.unsafe_ptr(),
            p_tt.unsafe_ptr(),
            grid_dim=(ATTN_HQ, M, 1),
            block_dim=(128, 1, 1),
        )


def _hc_rmsnorm_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    streams_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_norm_ptr: Pointer[Float32, MutAnyOrigin],
):
    """Fused HC-4 per-stream RMSNorm -> flattened [M, 8192] BF16 (Grid=(4, M), Block=256)."""
    var c = Int(block_idx.x)
    var t = Int(block_idx.y)
    var tid = Int(thread_idx.x)
    var wid = tid >> 5
    var lane = Int(lane_id())
    var s_base = (t * 4 + c) * 2048
    var w_base = c * 2048
    var red_smem = stack_allocation[8, Float32, address_space=AddressSpace.shared]()

    var xv = streams_ptr.unsafe_load[width=8, alignment=16](s_base + tid * 8).cast[DType.float32]()
    var wv = w_norm_ptr.unsafe_load[width=8, alignment=16](w_base + tid * 8)
    var sq = warp.sum((xv * xv).reduce_add())
    if lane == 0:
        red_smem[unsafe_offset=wid] = sq
    barrier()

    var total_sq = Float32(0.0)
    comptime for i in range(8):
        total_sq += red_smem[unsafe_offset=i]
    var inv = rsqrt(total_sq * Float32(1.0 / 2048.0) + EPS)
    var out_v = (xv * inv * wv).cast[DType.bfloat16]()
    out_ptr.unsafe_store[alignment=16](s_base + tid * 8, out_v)


def _hc_down_inject_silu_kernel(
    lo_out_ptr: Pointer[BFloat16, MutAnyOrigin],
    inj_out_ptr: Pointer[Float32, MutAnyOrigin],
    xn_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[Int8, MutAnyOrigin],
    s_ptr: Pointer[BFloat16, MutAnyOrigin],
):
    """Fused HC-4 down_inject W8A16 [260, 8192] (4 warps/row Split-K) + *0.25 + split + silu(lo)!"""
    var n = Int(block_idx.x)
    var t = Int(block_idx.y)
    var wid = Int(thread_idx.x) >> 5
    var lane = Int(lane_id())
    var w_row = n * 8192
    var s_row = n * 256
    var xn_base = t * 8192
    var red_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()

    var acc = Float32(0.0)
    var chunk = (n + wid * 4) & 15
    comptime for it in range(4):
        var k = (chunk << 9) + lane * 16
        var w_vec = w_ptr.unsafe_load[width=16, alignment=16](w_row + k).cast[DType.float32]()
        var sc = Float32(s_ptr[unsafe_offset=s_row + (k >> 5)])
        var xv = xn_ptr.unsafe_load[width=16, alignment=16](xn_base + k).cast[DType.float32]()
        acc += (w_vec * xv).reduce_add() * sc
        chunk = (chunk + 1) & 15

    var ws = warp.sum(acc)
    if lane == 0:
        red_smem[unsafe_offset=wid] = ws
    barrier()

    if thread_idx.x == 0:
        var val = (
            red_smem[unsafe_offset=0] + red_smem[unsafe_offset=1]
            + red_smem[unsafe_offset=2] + red_smem[unsafe_offset=3]
        ) * Float32(0.25)
        if n < 256:
            lo_out_ptr[unsafe_offset=t * 256 + n] = BFloat16(val / (Float32(1.0) + exp(-val)))
        else:
            inj_out_ptr[unsafe_offset=t * 4 + (n - 256)] = val


def _hc_down_inject_silu_m3_kernel(
    lo_out_ptr: Pointer[BFloat16, MutAnyOrigin],
    inj_out_ptr: Pointer[Float32, MutAnyOrigin],
    xn_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[Int8, MutAnyOrigin],
    s_ptr: Pointer[BFloat16, MutAnyOrigin],
):
    """M=3 MTP-verify fused HC-4 down_inject: reads w_di [260, 8192] ONCE for all 3 tokens!"""
    var n = Int(block_idx.x)
    var wid = Int(thread_idx.x) >> 5
    var lane = Int(lane_id())
    var w_row = n * 8192
    var s_row = n * 256
    var red0 = stack_allocation[4, Float32, address_space=AddressSpace.shared]()
    var red1 = stack_allocation[4, Float32, address_space=AddressSpace.shared]()
    var red2 = stack_allocation[4, Float32, address_space=AddressSpace.shared]()

    var a0 = Float32(0.0)
    var a1 = Float32(0.0)
    var a2 = Float32(0.0)
    var chunk = (n + wid * 4) & 15
    comptime for it in range(4):
        var k = (chunk << 9) + lane * 16
        var ws = w_ptr.unsafe_load[width=16, alignment=16](w_row + k).cast[DType.float32]() * Float32(
            s_ptr[unsafe_offset=s_row + (k >> 5)]
        )
        a0 += (ws * xn_ptr.unsafe_load[width=16, alignment=16](k).cast[DType.float32]()).reduce_add()
        a1 += (ws * xn_ptr.unsafe_load[width=16, alignment=16](8192 + k).cast[DType.float32]()).reduce_add()
        a2 += (ws * xn_ptr.unsafe_load[width=16, alignment=16](16384 + k).cast[DType.float32]()).reduce_add()
        chunk = (chunk + 1) & 15

    var w0 = warp.sum(a0)
    var w1 = warp.sum(a1)
    var w2 = warp.sum(a2)
    if lane == 0:
        red0[unsafe_offset=wid] = w0
        red1[unsafe_offset=wid] = w1
        red2[unsafe_offset=wid] = w2
    barrier()

    if thread_idx.x == 0:
        var v0 = (red0[unsafe_offset=0] + red0[unsafe_offset=1] + red0[unsafe_offset=2] + red0[unsafe_offset=3]) * Float32(0.25)
        var v1 = (red1[unsafe_offset=0] + red1[unsafe_offset=1] + red1[unsafe_offset=2] + red1[unsafe_offset=3]) * Float32(0.25)
        var v2 = (red2[unsafe_offset=0] + red2[unsafe_offset=1] + red2[unsafe_offset=2] + red2[unsafe_offset=3]) * Float32(0.25)
        if n < 256:
            lo_out_ptr[unsafe_offset=n] = BFloat16(v0 / (Float32(1.0) + exp(-v0)))
            lo_out_ptr[unsafe_offset=256 + n] = BFloat16(v1 / (Float32(1.0) + exp(-v1)))
            lo_out_ptr[unsafe_offset=512 + n] = BFloat16(v2 / (Float32(1.0) + exp(-v2)))
        else:
            var ic = n - 256
            inj_out_ptr[unsafe_offset=ic] = v0
            inj_out_ptr[unsafe_offset=4 + ic] = v1
            inj_out_ptr[unsafe_offset=8 + ic] = v2


def _hc_down_inject_silu_m4_kernel(
    lo_out_ptr: Pointer[BFloat16, MutAnyOrigin],
    inj_out_ptr: Pointer[Float32, MutAnyOrigin],
    xn_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[Int8, MutAnyOrigin],
    s_ptr: Pointer[BFloat16, MutAnyOrigin],
):
    """M=4 MTP-verify fused HC-4 down_inject: reads w_di [260, 8192] ONCE for all 4 tokens!"""
    var n = Int(block_idx.x)
    var wid = Int(thread_idx.x) >> 5
    var lane = Int(lane_id())
    var w_row = n * 8192
    var s_row = n * 256
    var red0 = stack_allocation[4, Float32, address_space=AddressSpace.shared]()
    var red1 = stack_allocation[4, Float32, address_space=AddressSpace.shared]()
    var red2 = stack_allocation[4, Float32, address_space=AddressSpace.shared]()
    var red3 = stack_allocation[4, Float32, address_space=AddressSpace.shared]()

    var a0 = Float32(0.0); var a1 = Float32(0.0); var a2 = Float32(0.0); var a3 = Float32(0.0)
    var chunk = (n + wid * 4) & 15
    comptime for it in range(4):
        var k = (chunk << 9) + lane * 16
        var ws = w_ptr.unsafe_load[width=16, alignment=16](w_row + k).cast[DType.float32]() * Float32(
            s_ptr[unsafe_offset=s_row + (k >> 5)]
        )
        a0 += (ws * xn_ptr.unsafe_load[width=16, alignment=16](k).cast[DType.float32]()).reduce_add()
        a1 += (ws * xn_ptr.unsafe_load[width=16, alignment=16](8192 + k).cast[DType.float32]()).reduce_add()
        a2 += (ws * xn_ptr.unsafe_load[width=16, alignment=16](16384 + k).cast[DType.float32]()).reduce_add()
        a3 += (ws * xn_ptr.unsafe_load[width=16, alignment=16](24576 + k).cast[DType.float32]()).reduce_add()
        chunk = (chunk + 1) & 15

    var w0 = warp.sum(a0); var w1 = warp.sum(a1); var w2 = warp.sum(a2); var w3 = warp.sum(a3)
    if lane == 0:
        red0[unsafe_offset=wid] = w0
        red1[unsafe_offset=wid] = w1
        red2[unsafe_offset=wid] = w2
        red3[unsafe_offset=wid] = w3
    barrier()

    if thread_idx.x == 0:
        var v0 = (red0[unsafe_offset=0] + red0[unsafe_offset=1] + red0[unsafe_offset=2] + red0[unsafe_offset=3]) * Float32(0.25)
        var v1 = (red1[unsafe_offset=0] + red1[unsafe_offset=1] + red1[unsafe_offset=2] + red1[unsafe_offset=3]) * Float32(0.25)
        var v2 = (red2[unsafe_offset=0] + red2[unsafe_offset=1] + red2[unsafe_offset=2] + red2[unsafe_offset=3]) * Float32(0.25)
        var v3 = (red3[unsafe_offset=0] + red3[unsafe_offset=1] + red3[unsafe_offset=2] + red3[unsafe_offset=3]) * Float32(0.25)
        if n < 256:
            lo_out_ptr[unsafe_offset=n] = BFloat16(v0 / (Float32(1.0) + exp(-v0)))
            lo_out_ptr[unsafe_offset=256 + n] = BFloat16(v1 / (Float32(1.0) + exp(-v1)))
            lo_out_ptr[unsafe_offset=512 + n] = BFloat16(v2 / (Float32(1.0) + exp(-v2)))
            lo_out_ptr[unsafe_offset=768 + n] = BFloat16(v3 / (Float32(1.0) + exp(-v3)))
        else:
            var ic = n - 256
            inj_out_ptr[unsafe_offset=ic] = v0
            inj_out_ptr[unsafe_offset=4 + ic] = v1
            inj_out_ptr[unsafe_offset=8 + ic] = v2
            inj_out_ptr[unsafe_offset=12 + ic] = v3


def _moe_sh_hc_combine_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    streams_ptr: Pointer[BFloat16, MutAnyOrigin],
    exp_out_ptr: Pointer[BFloat16, MutAnyOrigin],
    top_vals_ptr: Pointer[Float32, MutAnyOrigin],
    sh_out_ptr: Pointer[BFloat16, MutAnyOrigin],
    sh_gate_ptr: Pointer[Float32, MutAnyOrigin],
    inject_ptr: Pointer[Float32, MutAnyOrigin],
):
    """Multi-token fused MoE 8-expert weighted sum + shared_expert * sh_gate + HC-4 residual combine!"""
    var h = Int(block_idx.x) * 128 + Int(thread_idx.x)
    var t = Int(block_idx.y)
    var exp_base = t * 8
    var acc = Float32(0.0)
    comptime for k in range(8):
        var ev = Float32(exp_out_ptr[unsafe_offset=(exp_base + k) * 2048 + h])
        acc += ev * top_vals_ptr[unsafe_offset=exp_base + k]
    var sh_v = Float32(sh_out_ptr[unsafe_offset=t * 2048 + h]) * sh_gate_ptr[unsafe_offset=t]
    var ffn_bf16 = Float32(BFloat16(acc + sh_v))
    var t_base = t * 8192
    comptime for c in range(4):
        var off = t_base + c * 2048 + h
        var s = Float32(streams_ptr[unsafe_offset=off])
        var inj = inject_ptr[unsafe_offset=t * 4 + c]
        var w = Float32(2.0) / (Float32(1.0) + exp(-inj))
        out_ptr[unsafe_offset=off] = BFloat16(s + ffn_bf16 * w)


@register("qwen4_hc_rmsnorm")
struct Qwen4HCRMSNorm:
    @staticmethod
    def execute[
        O: Output & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
    ](output: O, streams: S, w_norm: W, ctx: DeviceContext) raises where (
        O.dtype == DType.bfloat16 and S.dtype == DType.bfloat16 and W.dtype == DType.float32
    ):
        var o_tt = output.to_tile_tensor()
        var s_tt = streams.to_tile_tensor()
        var w_tt = w_norm.to_tile_tensor()
        var M = Int(o_tt.dim[0]())
        ctx.enqueue_function[_hc_rmsnorm_kernel](
            o_tt.unsafe_ptr(), s_tt.unsafe_ptr(), w_tt.unsafe_ptr(),
            grid_dim=(4, M, 1), block_dim=(256, 1, 1),
        )


@register("qwen4_hc_down_inject_silu")
struct Qwen4HCDownInjectSiLU:
    @staticmethod
    def execute[
        LO: Output & Tensor & TileTensorable,
        INJ: Output & Tensor & TileTensorable,
        XN: Input & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
    ](lo_out: LO, inj_out: INJ, xn: XN, weight: W, scales: S, ctx: DeviceContext) raises where (
        LO.dtype == DType.bfloat16
        and INJ.dtype == DType.float32
        and XN.dtype == DType.bfloat16
        and W.dtype == DType.int8
        and S.dtype == DType.bfloat16
    ):
        var lo_tt = lo_out.to_tile_tensor()
        var inj_tt = inj_out.to_tile_tensor()
        var xn_tt = xn.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var s_tt = scales.to_tile_tensor()
        var M = Int(lo_tt.dim[0]())
        if M == 3:
            ctx.enqueue_function[_hc_down_inject_silu_m3_kernel](
                lo_tt.unsafe_ptr(), inj_tt.unsafe_ptr(), xn_tt.unsafe_ptr(),
                w_tt.unsafe_ptr(), s_tt.unsafe_ptr(),
                grid_dim=(260, 1, 1), block_dim=(128, 1, 1),
            )
            return
        if M == 4:
            ctx.enqueue_function[_hc_down_inject_silu_m4_kernel](
                lo_tt.unsafe_ptr(), inj_tt.unsafe_ptr(), xn_tt.unsafe_ptr(),
                w_tt.unsafe_ptr(), s_tt.unsafe_ptr(),
                grid_dim=(260, 1, 1), block_dim=(128, 1, 1),
            )
            return
        ctx.enqueue_function[_hc_down_inject_silu_kernel](
            lo_tt.unsafe_ptr(), inj_tt.unsafe_ptr(), xn_tt.unsafe_ptr(),
            w_tt.unsafe_ptr(), s_tt.unsafe_ptr(),
            grid_dim=(260, M, 1), block_dim=(128, 1, 1),
        )


@register("qwen4_moe_sh_hc_combine")
struct Qwen4MoEShHCCombine:
    @staticmethod
    def execute[
        O: Output & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
        E: Input & Tensor & TileTensorable,
        TV: Input & Tensor & TileTensorable,
        SH: Input & Tensor & TileTensorable,
        SG: Input & Tensor & TileTensorable,
        INJ: Input & Tensor & TileTensorable,
    ](
        output: O,
        streams: S,
        exp_out: E,
        top_vals: TV,
        sh_out: SH,
        sh_gate: SG,
        inject: INJ,
        ctx: DeviceContext,
    ) raises where (
        O.dtype == DType.bfloat16
        and S.dtype == DType.bfloat16
        and E.dtype == DType.bfloat16
        and TV.dtype == DType.float32
        and SH.dtype == DType.bfloat16
        and SG.dtype == DType.float32
        and INJ.dtype == DType.float32
    ):
        var o_tt = output.to_tile_tensor()
        var s_tt = streams.to_tile_tensor()
        var e_tt = exp_out.to_tile_tensor()
        var tv_tt = top_vals.to_tile_tensor()
        var sh_tt = sh_out.to_tile_tensor()
        var sg_tt = sh_gate.to_tile_tensor()
        var inj_tt = inject.to_tile_tensor()
        var M = Int(o_tt.dim[0]())
        ctx.enqueue_function[_moe_sh_hc_combine_kernel](
            o_tt.unsafe_ptr(), s_tt.unsafe_ptr(), e_tt.unsafe_ptr(),
            tv_tt.unsafe_ptr(), sh_tt.unsafe_ptr(), sg_tt.unsafe_ptr(), inj_tt.unsafe_ptr(),
            grid_dim=(16, M, 1), block_dim=(128, 1, 1),
        )


def _gdn_conv_verify_m3_kernel(
    conv_st_ptr: Pointer[Float32, MutAnyOrigin],
    conv_s0_ptr: Pointer[Float32, MutAnyOrigin],
    conv_s1_ptr: Pointer[Float32, MutAnyOrigin],
    qkvz_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_conv_ptr: Pointer[Float32, MutAnyOrigin],
):
    """3-token causal conv1d + silu with zero-copy snapshots:
    conv_s0: [0..2]=hist after t0, [3]=conv_out(t0)
    conv_s1: [0..2]=hist after t1, [3]=conv_out(t1)
    conv_st: [0..2]=hist after t2, [3]=conv_out(t2)
    """
    var c = Int(block_idx.x) * 128 + Int(thread_idx.x)
    var h0 = conv_st_ptr[unsafe_offset=c]
    var h1 = conv_st_ptr[unsafe_offset=CONV_C + c]
    var h2 = conv_st_ptr[unsafe_offset=2 * CONV_C + c]
    var w4 = w_conv_ptr.unsafe_load[width=4, alignment=16](c * 4)

    # Token 0
    var x0 = Float32(qkvz_ptr[unsafe_offset=c])
    var c0 = h0 * w4[0] + h1 * w4[1] + h2 * w4[2] + x0 * w4[3]
    conv_s0_ptr[unsafe_offset=c] = h1
    conv_s0_ptr[unsafe_offset=CONV_C + c] = h2
    conv_s0_ptr[unsafe_offset=2 * CONV_C + c] = x0
    conv_s0_ptr[unsafe_offset=3 * CONV_C + c] = c0 / (Float32(1.0) + exp(-c0))

    # Token 1
    var x1 = Float32(qkvz_ptr[unsafe_offset=12288 + c])
    var c1 = h1 * w4[0] + h2 * w4[1] + x0 * w4[2] + x1 * w4[3]
    conv_s1_ptr[unsafe_offset=c] = h2
    conv_s1_ptr[unsafe_offset=CONV_C + c] = x0
    conv_s1_ptr[unsafe_offset=2 * CONV_C + c] = x1
    conv_s1_ptr[unsafe_offset=3 * CONV_C + c] = c1 / (Float32(1.0) + exp(-c1))

    # Token 2
    var x2 = Float32(qkvz_ptr[unsafe_offset=24576 + c])
    var c2 = h2 * w4[0] + x0 * w4[1] + x1 * w4[2] + x2 * w4[3]
    conv_st_ptr[unsafe_offset=c] = x0
    conv_st_ptr[unsafe_offset=CONV_C + c] = x1
    conv_st_ptr[unsafe_offset=2 * CONV_C + c] = x2
    conv_st_ptr[unsafe_offset=3 * CONV_C + c] = c2 / (Float32(1.0) + exp(-c2))


@always_inline
def _gdn_one_step(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    out_t_off: Int,
    conv_row3_ptr: Pointer[Float32, MutAnyOrigin],
    s_in_ptr: Pointer[Float32, MutAnyOrigin],
    s_out_ptr: Pointer[Float32, MutAnyOrigin],
    qkvz_t_ptr: Pointer[BFloat16, MutAnyOrigin],
    qkvz_t_off: Int,
    ba_ptr: Pointer[BFloat16, MutAnyOrigin],
    ba_t_off: Int,
    ssm_a_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_dt_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_norm_ptr: Pointer[Float32, MutAnyOrigin],
    h: Int,
    j: Int,
    wid: Int,
    lane: Int,
    hk: Int,
    q_smem: Pointer[Float32, MutAnyOrigin, address_space=AddressSpace.shared],
    k_smem: Pointer[Float32, MutAnyOrigin, address_space=AddressSpace.shared],
    red_smem: Pointer[Float32, MutAnyOrigin, address_space=AddressSpace.shared],
):
    var c_q = conv_row3_ptr[unsafe_offset=3 * CONV_C + hk * D_HEAD + j]
    var c_k = conv_row3_ptr[unsafe_offset=3 * CONV_C + 2048 + hk * D_HEAD + j]
    var v_val = conv_row3_ptr[unsafe_offset=3 * CONV_C + 4096 + h * D_HEAD + j]

    var q_sq = warp.sum(c_q * c_q)
    if lane == 0:
        red_smem[unsafe_offset=wid] = q_sq
    barrier()
    var q_inv = rsqrt(
        red_smem[unsafe_offset=0] + red_smem[unsafe_offset=1]
        + red_smem[unsafe_offset=2] + red_smem[unsafe_offset=3] + EPS
    )
    q_smem[unsafe_offset=j] = c_q * q_inv
    barrier()

    var k_sq = warp.sum(c_k * c_k)
    if lane == 0:
        red_smem[unsafe_offset=wid] = k_sq
    barrier()
    var k_inv = rsqrt(
        red_smem[unsafe_offset=0] + red_smem[unsafe_offset=1]
        + red_smem[unsafe_offset=2] + red_smem[unsafe_offset=3] + EPS
    )
    k_smem[unsafe_offset=j] = c_k * k_inv
    barrier()

    var beta_raw = Float32(ba_ptr[unsafe_offset=ba_t_off + h])
    var alpha_raw = Float32(ba_ptr[unsafe_offset=ba_t_off + 32 + h])
    var beta_val = Float32(1.0) / (Float32(1.0) + exp(-beta_raw))
    var ab = alpha_raw + ssm_dt_ptr[unsafe_offset=h]
    var abs_ab = ab if ab >= Float32(0.0) else -ab
    var max_ab = ab if ab >= Float32(0.0) else Float32(0.0)
    var softplus = max_ab + log(Float32(1.0) + exp(-abs_ab))
    var g_val = exp(softplus * ssm_a_ptr[unsafe_offset=h])

    var base = h * (D_HEAD * D_HEAD) + j
    var i_start = (h & 31) * 4
    var dot_sk = Float32(0.0)
    var it = 0
    while it < 32:
        var i = (i_start + it * 4) & 127
        var kv = k_smem.unsafe_load[width=4, alignment=16](i)
        var off0 = base + i * D_HEAD
        var s0 = s_in_ptr[unsafe_offset=off0]
        var s1 = s_in_ptr[unsafe_offset=off0 + D_HEAD]
        var s2 = s_in_ptr[unsafe_offset=off0 + 2 * D_HEAD]
        var s3 = s_in_ptr[unsafe_offset=off0 + 3 * D_HEAD]
        dot_sk += s0 * kv[0] + s1 * kv[1] + s2 * kv[2] + s3 * kv[3]
        it += 1

    var delta = (v_val - dot_sk * g_val) * beta_val

    var dot_sq = Float32(0.0)
    it = 0
    while it < 32:
        var i = (i_start + it * 4) & 127
        var kv = k_smem.unsafe_load[width=4, alignment=16](i)
        var qv = q_smem.unsafe_load[width=4, alignment=16](i)
        var off0 = base + i * D_HEAD
        var off1 = off0 + D_HEAD
        var off2 = off1 + D_HEAD
        var off3 = off2 + D_HEAD
        var s0 = s_in_ptr[unsafe_offset=off0] * g_val + kv[0] * delta
        var s1 = s_in_ptr[unsafe_offset=off1] * g_val + kv[1] * delta
        var s2 = s_in_ptr[unsafe_offset=off2] * g_val + kv[2] * delta
        var s3 = s_in_ptr[unsafe_offset=off3] * g_val + kv[3] * delta
        s_out_ptr[unsafe_offset=off0] = s0
        s_out_ptr[unsafe_offset=off1] = s1
        s_out_ptr[unsafe_offset=off2] = s2
        s_out_ptr[unsafe_offset=off3] = s3
        dot_sq += s0 * qv[0] + s1 * qv[1] + s2 * qv[2] + s3 * qv[3]
        it += 1

    var raw_o = dot_sq * INV_SQRT_D
    var o_sq = warp.sum(raw_o * raw_o)
    if lane == 0:
        red_smem[unsafe_offset=wid] = o_sq
    barrier()
    var mean_sq = (
        red_smem[unsafe_offset=0] + red_smem[unsafe_offset=1]
        + red_smem[unsafe_offset=2] + red_smem[unsafe_offset=3]
    ) * Float32(1.0 / 128.0)
    var normed = raw_o * rsqrt(mean_sq + EPS) * ssm_norm_ptr[unsafe_offset=j]
    var z_raw = Float32(qkvz_t_ptr[unsafe_offset=qkvz_t_off + 8192 + h * D_HEAD + j])
    var z_sig = Float32(1.0) / (Float32(1.0) + exp(-z_raw))
    out_ptr[unsafe_offset=out_t_off + h * D_HEAD + j] = BFloat16(normed * z_sig)


def _gdn_verify_m3_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    conv_st_ptr: Pointer[Float32, MutAnyOrigin],
    conv_s0_ptr: Pointer[Float32, MutAnyOrigin],
    conv_s1_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_st_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_s0_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_s1_ptr: Pointer[Float32, MutAnyOrigin],
    qkvz_ptr: Pointer[BFloat16, MutAnyOrigin],
    ba_ptr: Pointer[BFloat16, MutAnyOrigin],
    ssm_a_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_dt_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_norm_ptr: Pointer[Float32, MutAnyOrigin],
):
    """M=3 MTP verify GDN recurrence: reads ssm_st ONCE from DRAM, snapshots s0 & s1 for 0-copy rollback!"""
    var h = Int(block_idx.x)
    var j = Int(thread_idx.x)
    var wid = j >> 5
    var lane = Int(lane_id())
    var hk = h % H_K
    var q_smem = stack_allocation[D_HEAD, Float32, address_space=AddressSpace.shared]()
    var k_smem = stack_allocation[D_HEAD, Float32, address_space=AddressSpace.shared]()
    var red_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()

    _gdn_one_step(out_ptr, 0, conv_s0_ptr, ssm_st_ptr, ssm_s0_ptr, qkvz_ptr, 0, ba_ptr, 0,
                  ssm_a_ptr, ssm_dt_ptr, ssm_norm_ptr, h, j, wid, lane, hk, q_smem, k_smem, red_smem)
    _gdn_one_step(out_ptr, Z_DIM, conv_s1_ptr, ssm_s0_ptr, ssm_s1_ptr, qkvz_ptr, 12288, ba_ptr, 64,
                  ssm_a_ptr, ssm_dt_ptr, ssm_norm_ptr, h, j, wid, lane, hk, q_smem, k_smem, red_smem)
    _gdn_one_step(out_ptr, 2 * Z_DIM, conv_st_ptr, ssm_s1_ptr, ssm_st_ptr, qkvz_ptr, 24576, ba_ptr, 128,
                  ssm_a_ptr, ssm_dt_ptr, ssm_norm_ptr, h, j, wid, lane, hk, q_smem, k_smem, red_smem)


def _gdn_conv_verify_m4_kernel(
    conv_st_ptr: Pointer[Float32, MutAnyOrigin],
    conv_s0_ptr: Pointer[Float32, MutAnyOrigin],
    conv_s1_ptr: Pointer[Float32, MutAnyOrigin],
    conv_s2_ptr: Pointer[Float32, MutAnyOrigin],
    qkvz_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_conv_ptr: Pointer[Float32, MutAnyOrigin],
):
    """4-token causal conv1d + silu with 3 zero-copy snapshots (s0, s1, s2, st)."""
    var c = Int(block_idx.x) * 128 + Int(thread_idx.x)
    var h0 = conv_st_ptr[unsafe_offset=c]
    var h1 = conv_st_ptr[unsafe_offset=CONV_C + c]
    var h2 = conv_st_ptr[unsafe_offset=2 * CONV_C + c]
    var w4 = w_conv_ptr.unsafe_load[width=4, alignment=16](c * 4)

    var x0 = Float32(qkvz_ptr[unsafe_offset=c])
    var c0 = h0 * w4[0] + h1 * w4[1] + h2 * w4[2] + x0 * w4[3]
    conv_s0_ptr[unsafe_offset=c] = h1
    conv_s0_ptr[unsafe_offset=CONV_C + c] = h2
    conv_s0_ptr[unsafe_offset=2 * CONV_C + c] = x0
    conv_s0_ptr[unsafe_offset=3 * CONV_C + c] = c0 / (Float32(1.0) + exp(-c0))

    var x1 = Float32(qkvz_ptr[unsafe_offset=12288 + c])
    var c1 = h1 * w4[0] + h2 * w4[1] + x0 * w4[2] + x1 * w4[3]
    conv_s1_ptr[unsafe_offset=c] = h2
    conv_s1_ptr[unsafe_offset=CONV_C + c] = x0
    conv_s1_ptr[unsafe_offset=2 * CONV_C + c] = x1
    conv_s1_ptr[unsafe_offset=3 * CONV_C + c] = c1 / (Float32(1.0) + exp(-c1))

    var x2 = Float32(qkvz_ptr[unsafe_offset=24576 + c])
    var c2 = h2 * w4[0] + x0 * w4[1] + x1 * w4[2] + x2 * w4[3]
    conv_s2_ptr[unsafe_offset=c] = x0
    conv_s2_ptr[unsafe_offset=CONV_C + c] = x1
    conv_s2_ptr[unsafe_offset=2 * CONV_C + c] = x2
    conv_s2_ptr[unsafe_offset=3 * CONV_C + c] = c2 / (Float32(1.0) + exp(-c2))

    var x3 = Float32(qkvz_ptr[unsafe_offset=36864 + c])
    var c3 = x0 * w4[0] + x1 * w4[1] + x2 * w4[2] + x3 * w4[3]
    conv_st_ptr[unsafe_offset=c] = x1
    conv_st_ptr[unsafe_offset=CONV_C + c] = x2
    conv_st_ptr[unsafe_offset=2 * CONV_C + c] = x3
    conv_st_ptr[unsafe_offset=3 * CONV_C + c] = c3 / (Float32(1.0) + exp(-c3))


def _gdn_verify_m4_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    conv_st_ptr: Pointer[Float32, MutAnyOrigin],
    conv_s0_ptr: Pointer[Float32, MutAnyOrigin],
    conv_s1_ptr: Pointer[Float32, MutAnyOrigin],
    conv_s2_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_st_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_s0_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_s1_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_s2_ptr: Pointer[Float32, MutAnyOrigin],
    qkvz_ptr: Pointer[BFloat16, MutAnyOrigin],
    ba_ptr: Pointer[BFloat16, MutAnyOrigin],
    ssm_a_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_dt_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_norm_ptr: Pointer[Float32, MutAnyOrigin],
):
    """M=4 (k_draft=3) MTP verify GDN recurrence: reads ssm_st ONCE, saves s0/s1/s2 for 0-copy rollback!"""
    var h = Int(block_idx.x)
    var j = Int(thread_idx.x)
    var wid = j >> 5
    var lane = Int(lane_id())
    var hk = h % H_K
    var q_smem = stack_allocation[D_HEAD, Float32, address_space=AddressSpace.shared]()
    var k_smem = stack_allocation[D_HEAD, Float32, address_space=AddressSpace.shared]()
    var red_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()

    _gdn_one_step(out_ptr, 0, conv_s0_ptr, ssm_st_ptr, ssm_s0_ptr, qkvz_ptr, 0, ba_ptr, 0,
                  ssm_a_ptr, ssm_dt_ptr, ssm_norm_ptr, h, j, wid, lane, hk, q_smem, k_smem, red_smem)
    _gdn_one_step(out_ptr, Z_DIM, conv_s1_ptr, ssm_s0_ptr, ssm_s1_ptr, qkvz_ptr, 12288, ba_ptr, 64,
                  ssm_a_ptr, ssm_dt_ptr, ssm_norm_ptr, h, j, wid, lane, hk, q_smem, k_smem, red_smem)
    _gdn_one_step(out_ptr, 2 * Z_DIM, conv_s2_ptr, ssm_s1_ptr, ssm_s2_ptr, qkvz_ptr, 24576, ba_ptr, 128,
                  ssm_a_ptr, ssm_dt_ptr, ssm_norm_ptr, h, j, wid, lane, hk, q_smem, k_smem, red_smem)
    _gdn_one_step(out_ptr, 3 * Z_DIM, conv_st_ptr, ssm_s2_ptr, ssm_st_ptr, qkvz_ptr, 36864, ba_ptr, 192,
                  ssm_a_ptr, ssm_dt_ptr, ssm_norm_ptr, h, j, wid, lane, hk, q_smem, k_smem, red_smem)


def _gdn_conv_step_t_kernel(
    conv_st_ptr: Pointer[Float32, MutAnyOrigin],
    qkvz_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_conv_ptr: Pointer[Float32, MutAnyOrigin],
    t_idx: Int32,
):
    var c = Int(block_idx.x) * 128 + Int(thread_idx.x)
    var h0 = conv_st_ptr[unsafe_offset=c]
    var h1 = conv_st_ptr[unsafe_offset=CONV_C + c]
    var h2 = conv_st_ptr[unsafe_offset=2 * CONV_C + c]
    var h3 = Float32(qkvz_ptr[unsafe_offset=Int(t_idx) * 12288 + c])
    var w4 = w_conv_ptr.unsafe_load[width=4, alignment=16](c * 4)
    var conv = h0 * w4[0] + h1 * w4[1] + h2 * w4[2] + h3 * w4[3]
    conv_st_ptr[unsafe_offset=c] = h1
    conv_st_ptr[unsafe_offset=CONV_C + c] = h2
    conv_st_ptr[unsafe_offset=2 * CONV_C + c] = h3
    conv_st_ptr[unsafe_offset=3 * CONV_C + c] = conv / (Float32(1.0) + exp(-conv))


def _gdn_recur_step_t_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    conv_st_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_st_ptr: Pointer[Float32, MutAnyOrigin],
    qkvz_ptr: Pointer[BFloat16, MutAnyOrigin],
    ba_ptr: Pointer[BFloat16, MutAnyOrigin],
    ssm_a_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_dt_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_norm_ptr: Pointer[Float32, MutAnyOrigin],
    t_idx: Int32,
):
    var h = Int(block_idx.x)
    var j = Int(thread_idx.x)
    var wid = j >> 5
    var lane = Int(lane_id())
    var hk = h % H_K
    var t = Int(t_idx)
    var q_smem = stack_allocation[D_HEAD, Float32, address_space=AddressSpace.shared]()
    var k_smem = stack_allocation[D_HEAD, Float32, address_space=AddressSpace.shared]()
    var red_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()
    _gdn_one_step(out_ptr, t * Z_DIM, conv_st_ptr, ssm_st_ptr, ssm_st_ptr,
                  qkvz_ptr, t * 12288, ba_ptr, t * 64,
                  ssm_a_ptr, ssm_dt_ptr, ssm_norm_ptr, h, j, wid, lane, hk, q_smem, k_smem, red_smem)


def _mtp_eh_norm_concat_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    e_ptr: Pointer[BFloat16, MutAnyOrigin],
    h_ptr: Pointer[BFloat16, MutAnyOrigin],
    enorm_w_ptr: Pointer[Float32, MutAnyOrigin],
    hnorm_w_ptr: Pointer[Float32, MutAnyOrigin],
):
    """Layer-40 MTP input prep (Grid=M, Block=256):
    - e_norm = rms_norm_2048(e[t], enorm_w) [2048]
    - h_norm = rms_norm_8192(h[t], hnorm_w) [4, 2048] (ONE RMS across all 8192 dims, matching qwen4exp.cpp!)
    - out[t*4 + c, 0..2047] = e_norm, out[t*4 + c, 2048..4095] = h_norm[c] -> [M*4, 4096] BF16!
    """
    var t = Int(block_idx.x)
    var tid = Int(thread_idx.x)  # 0..255
    var wid = tid >> 5
    var lane = Int(lane_id())
    var e_base = t * 2048
    var h_base = t * 8192
    var o_base = t * 16384
    var red_smem = stack_allocation[8, Float32, address_space=AddressSpace.shared]()

    # 1) e_norm (2048 elems -> 8 per thread)
    var ev = e_ptr.unsafe_load[width=8, alignment=16](e_base + tid * 8).cast[DType.float32]()
    var ew = enorm_w_ptr.unsafe_load[width=8, alignment=16](tid * 8)
    var e_sq = warp.sum((ev * ev).reduce_add())
    if lane == 0:
        red_smem[unsafe_offset=wid] = e_sq
    barrier()
    var e_tot = Float32(0.0)
    comptime for w in range(8):
        e_tot += red_smem[unsafe_offset=w]
    var e_norm = (ev * rsqrt(e_tot * Float32(1.0 / 2048.0) + EPS) * ew).cast[DType.bfloat16]()

    # 2) h_norm (ONE RMS over all 8192 elems -> 4 streams x 8 per thread)
    var h0 = h_ptr.unsafe_load[width=8, alignment=16](h_base + tid * 8).cast[DType.float32]()
    var h1 = h_ptr.unsafe_load[width=8, alignment=16](h_base + 2048 + tid * 8).cast[DType.float32]()
    var h2 = h_ptr.unsafe_load[width=8, alignment=16](h_base + 4096 + tid * 8).cast[DType.float32]()
    var h3 = h_ptr.unsafe_load[width=8, alignment=16](h_base + 6144 + tid * 8).cast[DType.float32]()
    var h_sq = warp.sum((h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3).reduce_add())
    if lane == 0:
        red_smem[unsafe_offset=wid] = h_sq
    barrier()
    var h_tot = Float32(0.0)
    comptime for w in range(8):
        h_tot += red_smem[unsafe_offset=w]
    var h_inv = rsqrt(h_tot * Float32(1.0 / 8192.0) + EPS)

    var hw0 = hnorm_w_ptr.unsafe_load[width=8, alignment=16](tid * 8)
    var hw1 = hnorm_w_ptr.unsafe_load[width=8, alignment=16](2048 + tid * 8)
    var hw2 = hnorm_w_ptr.unsafe_load[width=8, alignment=16](4096 + tid * 8)
    var hw3 = hnorm_w_ptr.unsafe_load[width=8, alignment=16](6144 + tid * 8)

    # Write [M*4, 4096] BF16: row t*4 + c = [e_norm(0..2047), h_norm[c](2048..4095)]
    out_ptr.unsafe_store[alignment=16](o_base + 0 * 4096 + tid * 8, e_norm)
    out_ptr.unsafe_store[alignment=16](o_base + 0 * 4096 + 2048 + tid * 8, (h0 * h_inv * hw0).cast[DType.bfloat16]())
    out_ptr.unsafe_store[alignment=16](o_base + 1 * 4096 + tid * 8, e_norm)
    out_ptr.unsafe_store[alignment=16](o_base + 1 * 4096 + 2048 + tid * 8, (h1 * h_inv * hw1).cast[DType.bfloat16]())
    out_ptr.unsafe_store[alignment=16](o_base + 2 * 4096 + tid * 8, e_norm)
    out_ptr.unsafe_store[alignment=16](o_base + 2 * 4096 + 2048 + tid * 8, (h2 * h_inv * hw2).cast[DType.bfloat16]())
    out_ptr.unsafe_store[alignment=16](o_base + 3 * 4096 + tid * 8, e_norm)
    out_ptr.unsafe_store[alignment=16](o_base + 3 * 4096 + 2048 + tid * 8, (h3 * h_inv * hw3).cast[DType.bfloat16]())


@register("qwen4_gdn_verify_m3")
struct Qwen4GDNVerifyM3:
    @staticmethod
    def execute[
        O: Output & Tensor & TileTensorable,
        CS: MutableInput & Tensor & TileTensorable,
        CS0: MutableInput & Tensor & TileTensorable,
        CS1: MutableInput & Tensor & TileTensorable,
        SS: MutableInput & Tensor & TileTensorable,
        SS0: MutableInput & Tensor & TileTensorable,
        SS1: MutableInput & Tensor & TileTensorable,
        Q: Input & Tensor & TileTensorable,
        B: Input & Tensor & TileTensorable,
        WC: Input & Tensor & TileTensorable,
        SA: Input & Tensor & TileTensorable,
        DT: Input & Tensor & TileTensorable,
        SN: Input & Tensor & TileTensorable,
    ](
        output: O,
        conv_state: CS, conv_s0: CS0, conv_s1: CS1,
        ssm_state: SS, ssm_s0: SS0, ssm_s1: SS1,
        qkvz: Q, ba: B, w_conv: WC, ssm_a: SA, ssm_dt: DT, ssm_norm: SN,
        ctx: DeviceContext,
    ) raises where (
        O.dtype == DType.bfloat16
        and CS.dtype == DType.float32 and CS0.dtype == DType.float32 and CS1.dtype == DType.float32
        and SS.dtype == DType.float32 and SS0.dtype == DType.float32 and SS1.dtype == DType.float32
        and Q.dtype == DType.bfloat16 and B.dtype == DType.bfloat16
        and WC.dtype == DType.float32 and SA.dtype == DType.float32
        and DT.dtype == DType.float32 and SN.dtype == DType.float32
    ):
        var o_tt = output.to_tile_tensor()
        var cs_tt = conv_state.to_tile_tensor()
        var cs0_tt = conv_s0.to_tile_tensor()
        var cs1_tt = conv_s1.to_tile_tensor()
        var ss_tt = ssm_state.to_tile_tensor()
        var ss0_tt = ssm_s0.to_tile_tensor()
        var ss1_tt = ssm_s1.to_tile_tensor()
        var q_tt = qkvz.to_tile_tensor()
        var b_tt = ba.to_tile_tensor()
        var wc_tt = w_conv.to_tile_tensor()
        var sa_tt = ssm_a.to_tile_tensor()
        var dt_tt = ssm_dt.to_tile_tensor()
        var sn_tt = ssm_norm.to_tile_tensor()

        ctx.enqueue_function[_gdn_conv_verify_m3_kernel](
            cs_tt.unsafe_ptr(), cs0_tt.unsafe_ptr(), cs1_tt.unsafe_ptr(),
            q_tt.unsafe_ptr(), wc_tt.unsafe_ptr(),
            grid_dim=(CONV_C // 128, 1, 1), block_dim=(128, 1, 1),
        )
        ctx.enqueue_function[_gdn_verify_m3_kernel](
            o_tt.unsafe_ptr(), cs_tt.unsafe_ptr(), cs0_tt.unsafe_ptr(), cs1_tt.unsafe_ptr(),
            ss_tt.unsafe_ptr(), ss0_tt.unsafe_ptr(), ss1_tt.unsafe_ptr(),
            q_tt.unsafe_ptr(), b_tt.unsafe_ptr(), sa_tt.unsafe_ptr(), dt_tt.unsafe_ptr(), sn_tt.unsafe_ptr(),
            grid_dim=(H_V, 1, 1), block_dim=(D_HEAD, 1, 1),
        )


@register("qwen4_gdn_verify_m4")
struct Qwen4GDNVerifyM4:
    @staticmethod
    def execute[
        O: Output & Tensor & TileTensorable,
        CS: MutableInput & Tensor & TileTensorable,
        CS0: MutableInput & Tensor & TileTensorable,
        CS1: MutableInput & Tensor & TileTensorable,
        CS2: MutableInput & Tensor & TileTensorable,
        SS: MutableInput & Tensor & TileTensorable,
        SS0: MutableInput & Tensor & TileTensorable,
        SS1: MutableInput & Tensor & TileTensorable,
        SS2: MutableInput & Tensor & TileTensorable,
        Q: Input & Tensor & TileTensorable,
        B: Input & Tensor & TileTensorable,
        WC: Input & Tensor & TileTensorable,
        SA: Input & Tensor & TileTensorable,
        DT: Input & Tensor & TileTensorable,
        SN: Input & Tensor & TileTensorable,
    ](
        output: O,
        conv_state: CS, conv_s0: CS0, conv_s1: CS1, conv_s2: CS2,
        ssm_state: SS, ssm_s0: SS0, ssm_s1: SS1, ssm_s2: SS2,
        qkvz: Q, ba: B, w_conv: WC, ssm_a: SA, ssm_dt: DT, ssm_norm: SN,
        ctx: DeviceContext,
    ) raises where (
        O.dtype == DType.bfloat16
        and CS.dtype == DType.float32 and CS0.dtype == DType.float32
        and CS1.dtype == DType.float32 and CS2.dtype == DType.float32
        and SS.dtype == DType.float32 and SS0.dtype == DType.float32
        and SS1.dtype == DType.float32 and SS2.dtype == DType.float32
        and Q.dtype == DType.bfloat16 and B.dtype == DType.bfloat16
        and WC.dtype == DType.float32 and SA.dtype == DType.float32
        and DT.dtype == DType.float32 and SN.dtype == DType.float32
    ):
        var o_tt = output.to_tile_tensor()
        var cs_tt = conv_state.to_tile_tensor()
        var cs0_tt = conv_s0.to_tile_tensor()
        var cs1_tt = conv_s1.to_tile_tensor()
        var cs2_tt = conv_s2.to_tile_tensor()
        var ss_tt = ssm_state.to_tile_tensor()
        var ss0_tt = ssm_s0.to_tile_tensor()
        var ss1_tt = ssm_s1.to_tile_tensor()
        var ss2_tt = ssm_s2.to_tile_tensor()
        var q_tt = qkvz.to_tile_tensor()
        var b_tt = ba.to_tile_tensor()
        var wc_tt = w_conv.to_tile_tensor()
        var sa_tt = ssm_a.to_tile_tensor()
        var dt_tt = ssm_dt.to_tile_tensor()
        var sn_tt = ssm_norm.to_tile_tensor()

        ctx.enqueue_function[_gdn_conv_verify_m4_kernel](
            cs_tt.unsafe_ptr(), cs0_tt.unsafe_ptr(), cs1_tt.unsafe_ptr(), cs2_tt.unsafe_ptr(),
            q_tt.unsafe_ptr(), wc_tt.unsafe_ptr(),
            grid_dim=(CONV_C // 128, 1, 1), block_dim=(128, 1, 1),
        )
        ctx.enqueue_function[_gdn_verify_m4_kernel](
            o_tt.unsafe_ptr(), cs_tt.unsafe_ptr(), cs0_tt.unsafe_ptr(), cs1_tt.unsafe_ptr(), cs2_tt.unsafe_ptr(),
            ss_tt.unsafe_ptr(), ss0_tt.unsafe_ptr(), ss1_tt.unsafe_ptr(), ss2_tt.unsafe_ptr(),
            q_tt.unsafe_ptr(), b_tt.unsafe_ptr(), sa_tt.unsafe_ptr(), dt_tt.unsafe_ptr(), sn_tt.unsafe_ptr(),
            grid_dim=(H_V, 1, 1), block_dim=(D_HEAD, 1, 1),
        )


@register("qwen4_gdn_prefill_multi")
struct Qwen4GDNPrefillMulti:
    @staticmethod
    def execute[
        O: Output & Tensor & TileTensorable,
        CS: MutableInput & Tensor & TileTensorable,
        SS: MutableInput & Tensor & TileTensorable,
        Q: Input & Tensor & TileTensorable,
        B: Input & Tensor & TileTensorable,
        WC: Input & Tensor & TileTensorable,
        SA: Input & Tensor & TileTensorable,
        DT: Input & Tensor & TileTensorable,
        SN: Input & Tensor & TileTensorable,
    ](
        output: O, conv_state: CS, ssm_state: SS,
        qkvz: Q, ba: B, w_conv: WC, ssm_a: SA, ssm_dt: DT, ssm_norm: SN,
        ctx: DeviceContext,
    ) raises where (
        O.dtype == DType.bfloat16 and CS.dtype == DType.float32 and SS.dtype == DType.float32
        and Q.dtype == DType.bfloat16 and B.dtype == DType.bfloat16
        and WC.dtype == DType.float32 and SA.dtype == DType.float32
        and DT.dtype == DType.float32 and SN.dtype == DType.float32
    ):
        var o_tt = output.to_tile_tensor()
        var cs_tt = conv_state.to_tile_tensor()
        var ss_tt = ssm_state.to_tile_tensor()
        var q_tt = qkvz.to_tile_tensor()
        var b_tt = ba.to_tile_tensor()
        var wc_tt = w_conv.to_tile_tensor()
        var sa_tt = ssm_a.to_tile_tensor()
        var dt_tt = ssm_dt.to_tile_tensor()
        var sn_tt = ssm_norm.to_tile_tensor()
        var M = Int(o_tt.dim[0]())
        for t in range(M):
            ctx.enqueue_function[_gdn_conv_step_t_kernel](
                cs_tt.unsafe_ptr(), q_tt.unsafe_ptr(), wc_tt.unsafe_ptr(), Int32(t),
                grid_dim=(CONV_C // 128, 1, 1), block_dim=(128, 1, 1),
            )
            ctx.enqueue_function[_gdn_recur_step_t_kernel](
                o_tt.unsafe_ptr(), cs_tt.unsafe_ptr(), ss_tt.unsafe_ptr(),
                q_tt.unsafe_ptr(), b_tt.unsafe_ptr(), sa_tt.unsafe_ptr(), dt_tt.unsafe_ptr(), sn_tt.unsafe_ptr(),
                Int32(t),
                grid_dim=(H_V, 1, 1), block_dim=(D_HEAD, 1, 1),
            )


@register("qwen4_mtp_eh_norm_concat")
struct Qwen4MTPEHNormConcat:
    @staticmethod
    def execute[
        O: Output & Tensor & TileTensorable,
        E: Input & Tensor & TileTensorable,
        H: Input & Tensor & TileTensorable,
        EW: Input & Tensor & TileTensorable,
        HW: Input & Tensor & TileTensorable,
    ](output: O, e_emb: E, h_streams: H, enorm_w: EW, hnorm_w: HW, ctx: DeviceContext) raises where (
        O.dtype == DType.bfloat16 and E.dtype == DType.bfloat16 and H.dtype == DType.bfloat16
        and EW.dtype == DType.float32 and HW.dtype == DType.float32
    ):
        var o_tt = output.to_tile_tensor()
        var e_tt = e_emb.to_tile_tensor()
        var h_tt = h_streams.to_tile_tensor()
        var ew_tt = enorm_w.to_tile_tensor()
        var hw_tt = hnorm_w.to_tile_tensor()
        var M = Int(e_tt.dim[0]())
        ctx.enqueue_function[_mtp_eh_norm_concat_kernel](
            o_tt.unsafe_ptr(), e_tt.unsafe_ptr(), h_tt.unsafe_ptr(),
            ew_tt.unsafe_ptr(), hw_tt.unsafe_ptr(),
            grid_dim=(M, 1, 1), block_dim=(256, 1, 1),
        )
