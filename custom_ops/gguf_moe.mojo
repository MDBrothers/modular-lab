"""Native Mojo 1.4 GGUF kernels (v5 — zero scratch spills + fused HC-4 Q6_K + sh_gate).

Ops:
  - `grouped_matmul_iq4_xs_swiglu`: native IQ4_XS MoE (zero-spill scalar header + register-packed LUT)
  - `grouped_matmul_q4_k`:          native Q4_K MoE (zero-spill scalar header + 64-bit qs)
  - `linear_q5_k`:                  native Q5_K dense linear (zero-spill scalar header)
  - `linear_q6_k`:                  native Q6_K dense linear (lm_head: 233+ GB/s)
  - `qwen4_hc_up_q6k_collapse`:     fused Q6_K hc_up + sigmoid gate + 4-stream mean (4x less x-load!)
  - `qwen4_softmax_topk8`:          1-warp exact softmax + top-8 + normalize
  - `qwen4_router_topk8_shgate`:    1-warp exact softmax + top-8 + shared-expert gate sigmoid!
"""

from extensibility import Input, Output, Tensor, TileTensorable, register
from max.gpu import barrier, block_idx, lane_id, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from std.math import exp
from std.memory import Pointer, bitcast, stack_allocation


comptime WARP = 32
comptime WARPS_PER_BLOCK = 4
comptime BLOCK_THREADS = WARP * WARPS_PER_BLOCK
comptime LIN_WARPS_PER_BLOCK = 4
comptime LIN_BLOCK_THREADS = WARP * LIN_WARPS_PER_BLOCK

comptime IQ4_XS_BLOCK_BYTES = 136
comptime Q4_K_BLOCK_BYTES = 144
comptime Q5_K_BLOCK_BYTES = 176
comptime Q6_K_BLOCK_BYTES = 210
comptime Q6_K_ALIGNED_BYTES = 216

# Pack all 16 signed int8 IQ4_NL LUT values into 4 UInt32 immediate constants (used to init LDS LUT)
comptime LUT_W0 = UInt32(0xBFAD9881)
comptime LUT_W1 = UInt32(0xF6EADDCF)
comptime LUT_W2 = UInt32(0x26190D01)
comptime LUT_W3 = UInt32(0x71594535)


@always_inline
def _iq4nl_lookup(nib: UInt8) -> Float32:
    var w01 = LUT_W0 if (nib & 4) == 0 else LUT_W1
    var w23 = LUT_W2 if (nib & 4) == 0 else LUT_W3
    var w = w01 if (nib & 8) == 0 else w23
    var b = UInt8((w >> UInt32((nib & 3) * 8)) & 0xFF)
    return Float32(bitcast[DType.int8](b))


@always_inline
def _f16_from_u16(bits: UInt16) -> Float32:
    return bitcast[DType.float16](bits).cast[DType.float32]()


@always_inline
def _iq4xs_lane_dot8(
    blk_ptr: Pointer[UInt8, MutAnyOrigin],
    blk_off: Int,
    sub: Int,
    in_sub: Int,
    x_vec: SIMD[DType.float32, 8],
    lut: Pointer[Float32, MutAnyOrigin, address_space=AddressSpace.shared],
) -> Float32:
    # Single 64-bit aligned UInt32x2 header load -> 1 instruction scale unpack, ZERO scratch spill!
    var h2 = bitcast[DType.uint32, 2](blk_ptr.unsafe_load[width=8, alignment=8](blk_off))
    var d = _f16_from_u16(UInt16(h2[0] & 0xFFFF))
    var scales_h = h2[0] >> 16
    var sl = Int((h2[1] >> UInt32(sub * 4)) & 0x0F)
    var sh = Int((scales_h >> UInt32(2 * sub)) & 0x03)
    var dl = d * Float32((sl | (sh << 4)) - 32)

    var q_byte_off = blk_off + 8 + sub * 16 + (in_sub & 1) * 8
    var shift = UInt8((in_sub >> 1) * 4)
    var q8 = blk_ptr.unsafe_load[width=8, alignment=8](q_byte_off)
    var nibs = (q8 >> shift) & 0x0F

    var dot = Float32(0.0)
    comptime for i in range(8):
        dot += lut[unsafe_offset=Int(nibs[i])] * x_vec[i]
    return dot * dl


def _moe_iq4_xs_swiglu_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    wg_ptr: Pointer[UInt8, MutAnyOrigin],
    wu_ptr: Pointer[UInt8, MutAnyOrigin],
    offs_ptr: Pointer[UInt32, MutAnyOrigin],
    ids_ptr: Pointer[Int32, MutAnyOrigin],
    INTER: Int32,
    K: Int32,
    X_ROWS: Int32,
    N_SLOTS: Int32,
):
    var lut = stack_allocation[16, Float32, address_space=AddressSpace.shared]()
    if Int(thread_idx.x) < 16:
        lut[unsafe_offset=Int(thread_idx.x)] = _iq4nl_lookup(UInt8(thread_idx.x))
    barrier()

    var g = Int(block_idx.y)
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * WARPS_PER_BLOCK + warp_id
    var inter_int = Int(INTER)
    if n >= inter_int:
        return

    var t_start = Int(offs_ptr[unsafe_offset=g])
    var t_end = Int(offs_ptr[unsafe_offset=g + 1])
    if t_end <= t_start:
        return

    var e = Int(ids_ptr[unsafe_offset=g])
    var k_int = Int(K)
    var n_blocks = k_int >> 8
    var row_bytes = n_blocks * IQ4_XS_BLOCK_BYTES
    var row_off = (e * inter_int + n) * row_bytes

    var sub = lane >> 2
    var in_sub = lane & 3
    var k_lane = lane * 8
    var x_rows_i = Int(X_ROWS)
    var n_slots = Int(N_SLOTS)
    var b_mask = n_blocks - 1

    var t = t_start
    while t < t_end:
        var ag = Float32(0.0)
        var au = Float32(0.0)
        var x_row = 0 if x_rows_i == 1 else ((t >> 3) if (x_rows_i * 8 == n_slots) else t)
        var x_base = x_row * k_int
        var b = n & b_mask
        var it = 0
        while it < n_blocks:
            var k = (b << 8) + k_lane
            var xv = x_ptr.unsafe_load[width=8, alignment=16](x_base + k).cast[DType.float32]()
            var blk_off = row_off + b * IQ4_XS_BLOCK_BYTES
            ag += _iq4xs_lane_dot8(wg_ptr, blk_off, sub, in_sub, xv, lut)
            au += _iq4xs_lane_dot8(wu_ptr, blk_off, sub, in_sub, xv, lut)
            b = (b + 1) & b_mask
            it += 1
        var rg = warp.sum(ag)
        var ru = warp.sum(au)
        if lane == 0:
            out_ptr[unsafe_offset=t * inter_int + n] = BFloat16(
                (rg / (Float32(1.0) + exp(-rg))) * ru
            )
        t += 1


def _moe_q4_k_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
    offs_ptr: Pointer[UInt32, MutAnyOrigin],
    ids_ptr: Pointer[Int32, MutAnyOrigin],
    N: Int32,
    K: Int32,
):
    var g = Int(block_idx.y)
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * WARPS_PER_BLOCK + warp_id
    var n_int = Int(N)
    if n >= n_int:
        return

    var t_start = Int(offs_ptr[unsafe_offset=g])
    var t_end = Int(offs_ptr[unsafe_offset=g + 1])
    if t_end <= t_start:
        return

    var e = Int(ids_ptr[unsafe_offset=g])
    var k_int = Int(K)
    var n_blocks = k_int >> 8
    var row_bytes = n_blocks * Q4_K_BLOCK_BYTES
    var row_off = (e * n_int + n) * row_bytes

    var sub = lane >> 2
    var in_sub = lane & 3
    var k_lane = lane * 8
    var q_sub_off = 16 + (sub >> 1) * 32 + in_sub * 8
    var shift = UInt8((sub & 1) * 4)
    var sub_lo = sub < 4
    var sh8 = UInt32((sub & 3) * 8)
    var b_mask = n_blocks - 1

    var t = t_start
    while t < t_end:
        var acc = Float32(0.0)
        var x_base = t * k_int
        var b = n & b_mask
        var it = 0
        while it < n_blocks:
            var blk_off = row_off + b * Q4_K_BLOCK_BYTES
            # Single 128-bit UInt32x4 header load -> ZERO scratch spill, ZERO branch divergence!
            var h4 = bitcast[DType.uint32, 4](w_ptr.unsafe_load[width=16, alignment=16](blk_off))
            var d = _f16_from_u16(UInt16(h4[0] & 0xFFFF))
            var dmin = _f16_from_u16(UInt16(h4[0] >> 16))
            var b_d = (h4[1] >> sh8) & 0xFF
            var b_m = (h4[2] >> sh8) & 0xFF
            var b_md = (h4[3] >> sh8) & 0xFF
            var sc = (b_d & 0x3F) if sub_lo else ((b_md & 0x0F) | ((b_d >> 2) & 0x30))
            var m = (b_m & 0x3F) if sub_lo else ((b_md >> 4) | ((b_m >> 2) & 0x30))

            var dl = d * Float32(sc)
            var ml = dmin * Float32(m)

            var q8 = w_ptr.unsafe_load[width=8, alignment=8](blk_off + q_sub_off)
            var w_f32 = ((q8 >> shift) & 0x0F).cast[DType.float32]()
            var xv = x_ptr.unsafe_load[width=8, alignment=16](x_base + (b << 8) + k_lane).cast[DType.float32]()
            acc += (w_f32 * xv).reduce_add() * dl - xv.reduce_add() * ml
            b = (b + 1) & b_mask
            it += 1

        var res = warp.sum(acc)
        if lane == 0:
            out_ptr[unsafe_offset=t * n_int + n] = BFloat16(res)
        t += 1


def _linear_q5_k_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
    M: Int32,
    N: Int32,
    K: Int32,
):
    """Native Q5_K dense linear: 128-bit UInt32x4 header + block-swizzle + zero divergence!"""
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * LIN_WARPS_PER_BLOCK + warp_id
    var n_int = Int(N)
    if n >= n_int:
        return
    var t = Int(block_idx.y)
    if t >= Int(M):
        return

    var k_int = Int(K)
    var n_blocks = k_int >> 8
    var row_off = n * n_blocks * Q5_K_BLOCK_BYTES
    var x_base = t * k_int

    var sub = lane >> 2      # 0..7
    var in_sub = lane & 3    # 0..3
    var k_lane = lane * 8
    var qh_off = 16 + in_sub * 8
    var qs_off = 48 + (sub >> 1) * 32 + in_sub * 8
    var ql_shift = UInt8((sub & 1) * 4)
    var qh_shift = UInt8(sub)
    var sub_lo = sub < 4
    var sh8 = UInt32((sub & 3) * 8)
    var b_mask = n_blocks - 1

    var acc = Float32(0.0)
    var b = n & b_mask
    var it = 0
    while it < n_blocks:
        var blk_off = row_off + b * Q5_K_BLOCK_BYTES
        # Single 128-bit UInt32x4 header load -> ZERO scratch spill, ZERO branch divergence!
        var h4 = bitcast[DType.uint32, 4](w_ptr.unsafe_load[width=16, alignment=16](blk_off))
        var d = _f16_from_u16(UInt16(h4[0] & 0xFFFF))
        var dmin = _f16_from_u16(UInt16(h4[0] >> 16))
        var b_d = (h4[1] >> sh8) & 0xFF
        var b_m = (h4[2] >> sh8) & 0xFF
        var b_md = (h4[3] >> sh8) & 0xFF
        var sc = (b_d & 0x3F) if sub_lo else ((b_md & 0x0F) | ((b_d >> 2) & 0x30))
        var m = (b_m & 0x3F) if sub_lo else ((b_md >> 4) | ((b_m >> 2) & 0x30))

        var dl = d * Float32(sc)
        var ml = dmin * Float32(m)

        var qh8 = w_ptr.unsafe_load[width=8, alignment=8](blk_off + qh_off)
        var qs8 = w_ptr.unsafe_load[width=8, alignment=8](blk_off + qs_off)
        var ql = (qs8 >> ql_shift) & 0x0F
        var qh = (qh8 >> qh_shift) & 0x01
        var w_f32 = (ql | (qh << 4)).cast[DType.float32]()
        var xv = x_ptr.unsafe_load[width=8, alignment=16](x_base + (b << 8) + k_lane).cast[DType.float32]()
        acc += (w_f32 * xv).reduce_add() * dl - xv.reduce_add() * ml
        b = (b + 1) & b_mask
        it += 1

    var res = warp.sum(acc)
    if lane == 0:
        out_ptr[unsafe_offset=t * n_int + n] = BFloat16(res)


def _linear_q6_k_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
    M: Int32,
    N: Int32,
    K: Int32,
):
    """Native Q6_K dense linear: Y[M, N] = X[M, K] @ dequant_q6k(W[N, K_bytes]).T."""
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * LIN_WARPS_PER_BLOCK + warp_id
    var n_int = Int(N)
    if n >= n_int:
        return
    var t = Int(block_idx.y)
    if t >= Int(M):
        return

    var k_int = Int(K)
    var n_blocks = k_int >> 8
    var row_off = n * n_blocks * Q6_K_BLOCK_BYTES
    var x_base = t * k_int

    var sub = lane >> 2      # 0..7
    var in_sub = lane & 3    # 0..3
    var k_lane = lane * 8
    var half = sub >> 2      # 0..1
    var q_sub = sub & 3      # 0..3
    var ql_off = half * 64 + (q_sub & 1) * 32 + in_sub * 8
    var ql_shift = UInt8((q_sub >> 1) * 4)
    var qh_off = 128 + half * 32 + in_sub * 8
    var qh_shift = UInt8(q_sub * 2)
    var sc_off = 192 + (lane >> 1)  # 16 scales per 256 weights -> 2 lanes share 1 scale!

    var acc = Float32(0.0)
    var b = 0
    while b < n_blocks:
        var blk_off = row_off + b * Q6_K_BLOCK_BYTES
        var d = _f16_from_u16(
            UInt16(w_ptr[unsafe_offset=blk_off + 208])
            | (UInt16(w_ptr[unsafe_offset=blk_off + 209]) << 8)
        )
        var sc_i8 = bitcast[DType.int8](w_ptr[unsafe_offset=blk_off + sc_off])
        var dl = d * Float32(sc_i8)

        # Q6_K block is 210B (2-byte aligned)
        var ql8 = w_ptr.unsafe_load[width=8, alignment=2](blk_off + ql_off)
        var qh8 = w_ptr.unsafe_load[width=8, alignment=2](blk_off + qh_off)
        var q_u8 = ((ql8 >> ql_shift) & 0x0F) | (((qh8 >> qh_shift) & 0x03) << 4)
        var w_f32 = q_u8.cast[DType.float32]() - Float32(32.0)
        var xv = x_ptr.unsafe_load[width=8, alignment=16](x_base + (b << 8) + k_lane).cast[DType.float32]()
        acc += (w_f32 * xv).reduce_add() * dl
        b += 1

    var res = warp.sum(acc)
    if lane == 0:
        out_ptr[unsafe_offset=t * n_int + n] = BFloat16(res)


def _softmax_topk8_256_kernel(
    vals_ptr: Pointer[Float32, MutAnyOrigin],
    ids_ptr: Pointer[Int32, MutAnyOrigin],
    logits_ptr: Pointer[BFloat16, MutAnyOrigin],
):
    var lane = Int(lane_id())
    var v = logits_ptr.unsafe_load[width=8, alignment=16](lane * 8).cast[DType.float32]()
    var global_max = warp.max(v.reduce_max())
    var ev = exp(v - global_max)
    var probs = ev * (Float32(1.0) / warp.sum(ev.reduce_add()))

    var top_sum = Float32(0.0)
    for k_i in range(8):
        var gmax = warp.max(probs.reduce_max())
        var match_idx = Int32(999)
        comptime for j in range(8):
            if probs[j] == gmax and match_idx == 999:
                match_idx = Int32(lane * 8 + j)
        var win_idx = warp.min(match_idx)
        if lane == (Int(win_idx) >> 3):
            var win_j = Int(win_idx) & 7
            comptime for j in range(8):
                if j == win_j:
                    probs[j] = Float32(-1.0)
        if lane == 0:
            vals_ptr[unsafe_offset=k_i] = gmax
            ids_ptr[unsafe_offset=k_i] = win_idx
            top_sum += gmax

    if lane == 0:
        var inv_top = Float32(1.0) / top_sum
        for k_i in range(8):
            vals_ptr[unsafe_offset=k_i] = vals_ptr[unsafe_offset=k_i] * inv_top


@register("grouped_matmul_iq4_xs_swiglu")
struct GroupedMatmulIQ4XSSwiGLU:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        X: Input & Tensor & TileTensorable,
        WG: Input & Tensor & TileTensorable,
        WU: Input & Tensor & TileTensorable,
        O: Input & Tensor & TileTensorable,
        I: Input & Tensor & TileTensorable,
    ](
        output: Z,
        hidden_states: X,
        w_gate: WG,
        w_up: WU,
        expert_start_indices: O,
        expert_ids: I,
        ctx: DeviceContext,
    ) raises where (
        Z.dtype == DType.bfloat16
        and X.dtype == DType.bfloat16
        and WG.dtype == DType.uint8
        and WU.dtype == DType.uint8
        and O.dtype == DType.uint32
        and I.dtype == DType.int32
    ):
        var out_tt = output.to_tile_tensor()
        var x_tt = hidden_states.to_tile_tensor()
        var wg_tt = w_gate.to_tile_tensor()
        var wu_tt = w_up.to_tile_tensor()
        var o_tt = expert_start_indices.to_tile_tensor()
        var i_tt = expert_ids.to_tile_tensor()
        var inter = Int(out_tt.dim[1]())
        var K = Int(x_tt.dim[1]())
        var x_rows = Int(x_tt.dim[0]())
        var n_active = Int(i_tt.dim[0]())
        var grid_x = (inter + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK
        ctx.enqueue_function[_moe_iq4_xs_swiglu_kernel](
            out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), wg_tt.unsafe_ptr(), wu_tt.unsafe_ptr(),
            o_tt.unsafe_ptr(), i_tt.unsafe_ptr(), Int32(inter), Int32(K), Int32(x_rows), Int32(n_active),
            grid_dim=(grid_x, n_active, 1), block_dim=(BLOCK_THREADS, 1, 1),
        )


@register("grouped_matmul_q4_k")
struct GroupedMatmulQ4K:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        X: Input & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
        O: Input & Tensor & TileTensorable,
        I: Input & Tensor & TileTensorable,
    ](
        output: Z,
        hidden_states: X,
        weight: W,
        expert_start_indices: O,
        expert_ids: I,
        ctx: DeviceContext,
    ) raises where (
        Z.dtype == DType.bfloat16
        and X.dtype == DType.bfloat16
        and W.dtype == DType.uint8
        and O.dtype == DType.uint32
        and I.dtype == DType.int32
    ):
        var out_tt = output.to_tile_tensor()
        var x_tt = hidden_states.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var o_tt = expert_start_indices.to_tile_tensor()
        var i_tt = expert_ids.to_tile_tensor()
        var N = Int(out_tt.dim[1]())
        var K = Int(x_tt.dim[1]())
        var n_active = Int(i_tt.dim[0]())
        var grid_x = (N + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK
        ctx.enqueue_function[_moe_q4_k_kernel](
            out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), w_tt.unsafe_ptr(),
            o_tt.unsafe_ptr(), i_tt.unsafe_ptr(), Int32(N), Int32(K),
            grid_dim=(grid_x, n_active, 1), block_dim=(BLOCK_THREADS, 1, 1),
        )


def _linear_q5_k_tile3_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
    N: Int32,
    K: Int32,
):
    """M=3 MTP-verify Q5_K linear: reads every Q5_K weight block ONCE for all 3 tokens!"""
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * LIN_WARPS_PER_BLOCK + warp_id
    var n_int = Int(N)
    if n >= n_int:
        return

    var k_int = Int(K)
    var n_blocks = k_int >> 8
    var row_off = n * n_blocks * Q5_K_BLOCK_BYTES

    var sub = lane >> 2
    var in_sub = lane & 3
    var k_lane = lane * 8
    var qh_off = 16 + in_sub * 8
    var qs_off = 48 + (sub >> 1) * 32 + in_sub * 8
    var ql_shift = UInt8((sub & 1) * 4)
    var qh_shift = UInt8(sub)
    var sub_lo = sub < 4
    var sh8 = UInt32((sub & 3) * 8)
    var b_mask = n_blocks - 1

    var a0 = Float32(0.0)
    var a1 = Float32(0.0)
    var a2 = Float32(0.0)
    var b = n & b_mask
    var it = 0
    while it < n_blocks:
        var blk_off = row_off + b * Q5_K_BLOCK_BYTES
        var h4 = bitcast[DType.uint32, 4](w_ptr.unsafe_load[width=16, alignment=16](blk_off))
        var d = _f16_from_u16(UInt16(h4[0] & 0xFFFF))
        var dmin = _f16_from_u16(UInt16(h4[0] >> 16))
        var b_d = (h4[1] >> sh8) & 0xFF
        var b_m = (h4[2] >> sh8) & 0xFF
        var b_md = (h4[3] >> sh8) & 0xFF
        var sc = (b_d & 0x3F) if sub_lo else ((b_md & 0x0F) | ((b_d >> 2) & 0x30))
        var m = (b_m & 0x3F) if sub_lo else ((b_md >> 4) | ((b_m >> 2) & 0x30))
        var dl = d * Float32(sc)
        var ml = dmin * Float32(m)

        var qh8 = w_ptr.unsafe_load[width=8, alignment=8](blk_off + qh_off)
        var qs8 = w_ptr.unsafe_load[width=8, alignment=8](blk_off + qs_off)
        var w_f32 = (((qs8 >> ql_shift) & 0x0F) | (((qh8 >> qh_shift) & 0x01) << 4)).cast[DType.float32]() * dl - ml

        var ko = (b << 8) + k_lane
        a0 += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](ko).cast[DType.float32]()).reduce_add()
        a1 += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](k_int + ko).cast[DType.float32]()).reduce_add()
        a2 += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](2 * k_int + ko).cast[DType.float32]()).reduce_add()
        b = (b + 1) & b_mask
        it += 1

    var r0 = warp.sum(a0)
    var r1 = warp.sum(a1)
    var r2 = warp.sum(a2)
    if lane == 0:
        out_ptr[unsafe_offset=n] = BFloat16(r0)
        out_ptr[unsafe_offset=n_int + n] = BFloat16(r1)
        out_ptr[unsafe_offset=2 * n_int + n] = BFloat16(r2)


def _linear_q5_k_tile4_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
    M: Int32,
    N: Int32,
    K: Int32,
):
    """M-tiled (TILE_M=4) Q5_K linear for batched prefill: reads W ONCE per 4 tokens!"""
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * LIN_WARPS_PER_BLOCK + warp_id
    var n_int = Int(N)
    if n >= n_int:
        return
    var t0 = Int(block_idx.y) * 4
    if t0 + 4 > Int(M):
        return

    var k_int = Int(K)
    var n_blocks = k_int >> 8
    var row_off = n * n_blocks * Q5_K_BLOCK_BYTES

    var sub = lane >> 2
    var in_sub = lane & 3
    var k_lane = lane * 8
    var qh_off = 16 + in_sub * 8
    var qs_off = 48 + (sub >> 1) * 32 + in_sub * 8
    var ql_shift = UInt8((sub & 1) * 4)
    var qh_shift = UInt8(sub)
    var sub_lo = sub < 4
    var sh8 = UInt32((sub & 3) * 8)
    var b_mask = n_blocks - 1

    var a0 = Float32(0.0)
    var a1 = Float32(0.0)
    var a2 = Float32(0.0)
    var a3 = Float32(0.0)
    var xb0 = t0 * k_int
    var xb1 = (t0 + 1) * k_int
    var xb2 = (t0 + 2) * k_int
    var xb3 = (t0 + 3) * k_int
    var b = n & b_mask
    var it = 0
    while it < n_blocks:
        var blk_off = row_off + b * Q5_K_BLOCK_BYTES
        var h4 = bitcast[DType.uint32, 4](w_ptr.unsafe_load[width=16, alignment=16](blk_off))
        var d = _f16_from_u16(UInt16(h4[0] & 0xFFFF))
        var dmin = _f16_from_u16(UInt16(h4[0] >> 16))
        var b_d = (h4[1] >> sh8) & 0xFF
        var b_m = (h4[2] >> sh8) & 0xFF
        var b_md = (h4[3] >> sh8) & 0xFF
        var sc = (b_d & 0x3F) if sub_lo else ((b_md & 0x0F) | ((b_d >> 2) & 0x30))
        var m = (b_m & 0x3F) if sub_lo else ((b_md >> 4) | ((b_m >> 2) & 0x30))
        var dl = d * Float32(sc)
        var ml = dmin * Float32(m)

        var qh8 = w_ptr.unsafe_load[width=8, alignment=8](blk_off + qh_off)
        var qs8 = w_ptr.unsafe_load[width=8, alignment=8](blk_off + qs_off)
        var w_f32 = (((qs8 >> ql_shift) & 0x0F) | (((qh8 >> qh_shift) & 0x01) << 4)).cast[DType.float32]() * dl - ml

        var ko = (b << 8) + k_lane
        a0 += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](xb0 + ko).cast[DType.float32]()).reduce_add()
        a1 += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](xb1 + ko).cast[DType.float32]()).reduce_add()
        a2 += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](xb2 + ko).cast[DType.float32]()).reduce_add()
        a3 += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](xb3 + ko).cast[DType.float32]()).reduce_add()
        b = (b + 1) & b_mask
        it += 1

    var r0 = warp.sum(a0)
    var r1 = warp.sum(a1)
    var r2 = warp.sum(a2)
    var r3 = warp.sum(a3)
    if lane == 0:
        out_ptr[unsafe_offset=t0 * n_int + n] = BFloat16(r0)
        out_ptr[unsafe_offset=(t0 + 1) * n_int + n] = BFloat16(r1)
        out_ptr[unsafe_offset=(t0 + 2) * n_int + n] = BFloat16(r2)
        out_ptr[unsafe_offset=(t0 + 3) * n_int + n] = BFloat16(r3)


def _linear_q6_k_tile3_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
    N: Int32,
    K: Int32,
):
    """M=3 MTP-verify Q6_K linear (417 MB lm_head read ONCE for all 3 verification tokens!)."""
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * LIN_WARPS_PER_BLOCK + warp_id
    var n_int = Int(N)
    if n >= n_int:
        return

    var k_int = Int(K)
    var n_blocks = k_int >> 8
    var row_off = n * n_blocks * Q6_K_BLOCK_BYTES

    var sub = lane >> 2
    var in_sub = lane & 3
    var k_lane = lane * 8
    var half = sub >> 2
    var q_sub = sub & 3
    var ql_off = half * 64 + (q_sub & 1) * 32 + in_sub * 8
    var ql_shift = UInt8((q_sub >> 1) * 4)
    var qh_off = 128 + half * 32 + in_sub * 8
    var qh_shift = UInt8(q_sub * 2)
    var sc_off = 192 + (lane >> 1)

    var a0 = Float32(0.0)
    var a1 = Float32(0.0)
    var a2 = Float32(0.0)
    var b = 0
    while b < n_blocks:
        var blk_off = row_off + b * Q6_K_BLOCK_BYTES
        var d = _f16_from_u16(
            UInt16(w_ptr[unsafe_offset=blk_off + 208])
            | (UInt16(w_ptr[unsafe_offset=blk_off + 209]) << 8)
        )
        var sc_i8 = bitcast[DType.int8](w_ptr[unsafe_offset=blk_off + sc_off])
        var dl = d * Float32(sc_i8)

        var ql8 = w_ptr.unsafe_load[width=8, alignment=2](blk_off + ql_off)
        var qh8 = w_ptr.unsafe_load[width=8, alignment=2](blk_off + qh_off)
        var q_u8 = ((ql8 >> ql_shift) & 0x0F) | (((qh8 >> qh_shift) & 0x03) << 4)
        var w_f32 = (q_u8.cast[DType.float32]() - Float32(32.0)) * dl

        var ko = (b << 8) + k_lane
        a0 += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](ko).cast[DType.float32]()).reduce_add()
        a1 += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](k_int + ko).cast[DType.float32]()).reduce_add()
        a2 += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](2 * k_int + ko).cast[DType.float32]()).reduce_add()
        b += 1

    var r0 = warp.sum(a0)
    var r1 = warp.sum(a1)
    var r2 = warp.sum(a2)
    if lane == 0:
        out_ptr[unsafe_offset=n] = BFloat16(r0)
        out_ptr[unsafe_offset=n_int + n] = BFloat16(r1)
        out_ptr[unsafe_offset=2 * n_int + n] = BFloat16(r2)


def _linear_q6_k_tile4_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
    N: Int32,
    K: Int32,
):
    """M=4 MTP-verify Q6_K linear (417 MB lm_head read ONCE for all 4 verification tokens!)."""
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * LIN_WARPS_PER_BLOCK + warp_id
    var n_int = Int(N)
    if n >= n_int:
        return

    var k_int = Int(K)
    var n_blocks = k_int >> 8
    var row_off = n * n_blocks * Q6_K_BLOCK_BYTES

    var sub = lane >> 2
    var in_sub = lane & 3
    var k_lane = lane * 8
    var half = sub >> 2
    var q_sub = sub & 3
    var ql_off = half * 64 + (q_sub & 1) * 32 + in_sub * 8
    var ql_shift = UInt8((q_sub >> 1) * 4)
    var qh_off = 128 + half * 32 + in_sub * 8
    var qh_shift = UInt8(q_sub * 2)
    var sc_off = 192 + (lane >> 1)

    var a0 = Float32(0.0); var a1 = Float32(0.0); var a2 = Float32(0.0); var a3 = Float32(0.0)
    var b = 0
    while b < n_blocks:
        var blk_off = row_off + b * Q6_K_BLOCK_BYTES
        var d = _f16_from_u16(
            UInt16(w_ptr[unsafe_offset=blk_off + 208])
            | (UInt16(w_ptr[unsafe_offset=blk_off + 209]) << 8)
        )
        var sc_i8 = bitcast[DType.int8](w_ptr[unsafe_offset=blk_off + sc_off])
        var dl = d * Float32(sc_i8)

        var ql8 = w_ptr.unsafe_load[width=8, alignment=2](blk_off + ql_off)
        var qh8 = w_ptr.unsafe_load[width=8, alignment=2](blk_off + qh_off)
        var q_u8 = ((ql8 >> ql_shift) & 0x0F) | (((qh8 >> qh_shift) & 0x03) << 4)
        var w_f32 = (q_u8.cast[DType.float32]() - Float32(32.0)) * dl

        var ko = (b << 8) + k_lane
        a0 += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](ko).cast[DType.float32]()).reduce_add()
        a1 += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](k_int + ko).cast[DType.float32]()).reduce_add()
        a2 += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](2 * k_int + ko).cast[DType.float32]()).reduce_add()
        a3 += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](3 * k_int + ko).cast[DType.float32]()).reduce_add()
        b += 1

    var r0 = warp.sum(a0); var r1 = warp.sum(a1); var r2 = warp.sum(a2); var r3 = warp.sum(a3)
    if lane == 0:
        out_ptr[unsafe_offset=n] = BFloat16(r0)
        out_ptr[unsafe_offset=n_int + n] = BFloat16(r1)
        out_ptr[unsafe_offset=2 * n_int + n] = BFloat16(r2)
        out_ptr[unsafe_offset=3 * n_int + n] = BFloat16(r3)


@register("linear_q5_k")
struct LinearQ5K:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        X: Input & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
    ](
        output: Z,
        x: X,
        weight: W,
        ctx: DeviceContext,
    ) raises where (
        Z.dtype == DType.bfloat16
        and X.dtype == DType.bfloat16
        and W.dtype == DType.uint8
    ):
        var out_tt = output.to_tile_tensor()
        var x_tt = x.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var M = Int(x_tt.dim[0]())
        var K = Int(x_tt.dim[1]())
        var N = Int(out_tt.dim[1]())
        var grid_x = (N + LIN_WARPS_PER_BLOCK - 1) // LIN_WARPS_PER_BLOCK
        if M == 3:
            ctx.enqueue_function[_linear_q5_k_tile3_kernel](
                out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), w_tt.unsafe_ptr(),
                Int32(N), Int32(K),
                grid_dim=(grid_x, 1, 1), block_dim=(LIN_BLOCK_THREADS, 1, 1),
            )
            return
        if M >= 4 and (M & 3) == 0:
            ctx.enqueue_function[_linear_q5_k_tile4_kernel](
                out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), w_tt.unsafe_ptr(),
                Int32(M), Int32(N), Int32(K),
                grid_dim=(grid_x, M // 4, 1), block_dim=(LIN_BLOCK_THREADS, 1, 1),
            )
            return
        ctx.enqueue_function[_linear_q5_k_kernel](
            out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), w_tt.unsafe_ptr(),
            Int32(M), Int32(N), Int32(K),
            grid_dim=(grid_x, M, 1), block_dim=(LIN_BLOCK_THREADS, 1, 1),
        )


@register("linear_q6_k")
struct LinearQ6K:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        X: Input & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
    ](
        output: Z,
        x: X,
        weight: W,
        ctx: DeviceContext,
    ) raises where (
        Z.dtype == DType.bfloat16
        and X.dtype == DType.bfloat16
        and W.dtype == DType.uint8
    ):
        var out_tt = output.to_tile_tensor()
        var x_tt = x.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var M = Int(x_tt.dim[0]())
        var K = Int(x_tt.dim[1]())
        var N = Int(out_tt.dim[1]())
        var grid_x = (N + LIN_WARPS_PER_BLOCK - 1) // LIN_WARPS_PER_BLOCK
        if M == 3:
            ctx.enqueue_function[_linear_q6_k_tile3_kernel](
                out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), w_tt.unsafe_ptr(),
                Int32(N), Int32(K),
                grid_dim=(grid_x, 1, 1), block_dim=(LIN_BLOCK_THREADS, 1, 1),
            )
            return
        if M == 4:
            ctx.enqueue_function[_linear_q6_k_tile4_kernel](
                out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), w_tt.unsafe_ptr(),
                Int32(N), Int32(K),
                grid_dim=(grid_x, 1, 1), block_dim=(LIN_BLOCK_THREADS, 1, 1),
            )
            return
        ctx.enqueue_function[_linear_q6_k_kernel](
            out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), w_tt.unsafe_ptr(),
            Int32(M), Int32(N), Int32(K),
            grid_dim=(grid_x, M, 1), block_dim=(LIN_BLOCK_THREADS, 1, 1),
        )


@register("qwen4_softmax_topk8")
struct Qwen4SoftmaxTopK8:
    @staticmethod
    def execute[
        V: Output & Tensor & TileTensorable,
        I: Output & Tensor & TileTensorable,
        L: Input & Tensor & TileTensorable,
    ](
        top_vals: V,
        top_ids: I,
        logits: L,
        ctx: DeviceContext,
    ) raises where (
        V.dtype == DType.float32
        and I.dtype == DType.int32
        and L.dtype == DType.bfloat16
    ):
        var v_tt = top_vals.to_tile_tensor()
        var i_tt = top_ids.to_tile_tensor()
        var l_tt = logits.to_tile_tensor()
        ctx.enqueue_function[_softmax_topk8_256_kernel](
            v_tt.unsafe_ptr(), i_tt.unsafe_ptr(), l_tt.unsafe_ptr(),
            grid_dim=(1, 1, 1), block_dim=(WARP, 1, 1),
        )


def _hc_up_q6k_collapse_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    xn_ptr: Pointer[BFloat16, MutAnyOrigin],
    lo_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
):
    """Fused Q6_K hc_up ([8192, 216] 8B-aligned!) + sigmoid gate + 4-stream mean -> [M, 2048] BF16!
    grid_dim = (512, M, 1) -> handles any M >= 1; M=3 uses _hc_up_q6k_collapse_m3_kernel for 1x W load!
    """
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var h = Int(block_idx.x) * LIN_WARPS_PER_BLOCK + warp_id
    if h >= 2048:
        return
    var t = Int(block_idx.y)

    var sub = lane >> 2
    var in_sub = lane & 3
    var k_lane = lane * 8
    var half = sub >> 2
    var q_sub = sub & 3
    var ql_off = half * 64 + (q_sub & 1) * 32 + in_sub * 8
    var ql_shift = UInt8((q_sub >> 1) * 4)
    var qh_off = 128 + half * 32 + in_sub * 8
    var qh_shift = UInt8(q_sub * 2)
    var sc_off = 192 + (lane >> 1)

    var xv = lo_ptr.unsafe_load[width=8, alignment=16](t * 256 + k_lane).cast[DType.float32]()
    var xn_base = t * 8192

    var total = Float32(0.0)
    comptime for c in range(4):
        var row = c * 2048 + h
        var blk_off = row * Q6_K_ALIGNED_BYTES
        var d = _f16_from_u16(
            UInt16(w_ptr[unsafe_offset=blk_off + 208])
            | (UInt16(w_ptr[unsafe_offset=blk_off + 209]) << 8)
        )
        var sc_i8 = bitcast[DType.int8](w_ptr[unsafe_offset=blk_off + sc_off])
        var dl = d * Float32(sc_i8)

        var ql8 = w_ptr.unsafe_load[width=8, alignment=8](blk_off + ql_off)
        var qh8 = w_ptr.unsafe_load[width=8, alignment=8](blk_off + qh_off)
        var q_u8 = ((ql8 >> ql_shift) & 0x0F) | (((qh8 >> qh_shift) & 0x03) << 4)
        var w_f32 = q_u8.cast[DType.float32]() - Float32(32.0)
        var g_val = warp.sum((w_f32 * xv).reduce_add() * dl)
        if lane == 0:
            var x_val = Float32(xn_ptr[unsafe_offset=xn_base + row])
            total += x_val / (Float32(1.0) + exp(-g_val))

    if lane == 0:
        out_ptr[unsafe_offset=t * 2048 + h] = BFloat16(total * Float32(0.25))


def _hc_up_q6k_collapse_m3_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    xn_ptr: Pointer[BFloat16, MutAnyOrigin],
    lo_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
):
    """M=3 MTP-verify fused Q6_K hc_up + gate collapse: reads w_up [8192, 216] ONCE for all 3 tokens!"""
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var h = Int(block_idx.x) * LIN_WARPS_PER_BLOCK + warp_id
    if h >= 2048:
        return

    var sub = lane >> 2
    var in_sub = lane & 3
    var k_lane = lane * 8
    var half = sub >> 2
    var q_sub = sub & 3
    var ql_off = half * 64 + (q_sub & 1) * 32 + in_sub * 8
    var ql_shift = UInt8((q_sub >> 1) * 4)
    var qh_off = 128 + half * 32 + in_sub * 8
    var qh_shift = UInt8(q_sub * 2)
    var sc_off = 192 + (lane >> 1)

    var xv0 = lo_ptr.unsafe_load[width=8, alignment=16](k_lane).cast[DType.float32]()
    var xv1 = lo_ptr.unsafe_load[width=8, alignment=16](256 + k_lane).cast[DType.float32]()
    var xv2 = lo_ptr.unsafe_load[width=8, alignment=16](512 + k_lane).cast[DType.float32]()

    var tot0 = Float32(0.0)
    var tot1 = Float32(0.0)
    var tot2 = Float32(0.0)
    comptime for c in range(4):
        var row = c * 2048 + h
        var blk_off = row * Q6_K_ALIGNED_BYTES
        var d = _f16_from_u16(
            UInt16(w_ptr[unsafe_offset=blk_off + 208])
            | (UInt16(w_ptr[unsafe_offset=blk_off + 209]) << 8)
        )
        var sc_i8 = bitcast[DType.int8](w_ptr[unsafe_offset=blk_off + sc_off])
        var dl = d * Float32(sc_i8)

        var ql8 = w_ptr.unsafe_load[width=8, alignment=8](blk_off + ql_off)
        var qh8 = w_ptr.unsafe_load[width=8, alignment=8](blk_off + qh_off)
        var q_u8 = ((ql8 >> ql_shift) & 0x0F) | (((qh8 >> qh_shift) & 0x03) << 4)
        var w_f32 = (q_u8.cast[DType.float32]() - Float32(32.0)) * dl

        var g0 = warp.sum((w_f32 * xv0).reduce_add())
        var g1 = warp.sum((w_f32 * xv1).reduce_add())
        var g2 = warp.sum((w_f32 * xv2).reduce_add())
        if lane == 0:
            tot0 += Float32(xn_ptr[unsafe_offset=row]) / (Float32(1.0) + exp(-g0))
            tot1 += Float32(xn_ptr[unsafe_offset=8192 + row]) / (Float32(1.0) + exp(-g1))
            tot2 += Float32(xn_ptr[unsafe_offset=16384 + row]) / (Float32(1.0) + exp(-g2))

    if lane == 0:
        out_ptr[unsafe_offset=h] = BFloat16(tot0 * Float32(0.25))
        out_ptr[unsafe_offset=2048 + h] = BFloat16(tot1 * Float32(0.25))
        out_ptr[unsafe_offset=4096 + h] = BFloat16(tot2 * Float32(0.25))


def _hc_up_q6k_collapse_m4_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    xn_ptr: Pointer[BFloat16, MutAnyOrigin],
    lo_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
):
    """M=4 MTP-verify fused Q6_K hc_up + gate collapse: reads w_up [8192, 216] ONCE for all 4 tokens!"""
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var h = Int(block_idx.x) * LIN_WARPS_PER_BLOCK + warp_id
    if h >= 2048:
        return

    var sub = lane >> 2
    var in_sub = lane & 3
    var k_lane = lane * 8
    var half = sub >> 2
    var q_sub = sub & 3
    var ql_off = half * 64 + (q_sub & 1) * 32 + in_sub * 8
    var ql_shift = UInt8((q_sub >> 1) * 4)
    var qh_off = 128 + half * 32 + in_sub * 8
    var qh_shift = UInt8(q_sub * 2)
    var sc_off = 192 + (lane >> 1)

    var xv0 = lo_ptr.unsafe_load[width=8, alignment=16](k_lane).cast[DType.float32]()
    var xv1 = lo_ptr.unsafe_load[width=8, alignment=16](256 + k_lane).cast[DType.float32]()
    var xv2 = lo_ptr.unsafe_load[width=8, alignment=16](512 + k_lane).cast[DType.float32]()
    var xv3 = lo_ptr.unsafe_load[width=8, alignment=16](768 + k_lane).cast[DType.float32]()

    var tot0 = Float32(0.0); var tot1 = Float32(0.0); var tot2 = Float32(0.0); var tot3 = Float32(0.0)
    comptime for c in range(4):
        var row = c * 2048 + h
        var blk_off = row * Q6_K_ALIGNED_BYTES
        var d = _f16_from_u16(
            UInt16(w_ptr[unsafe_offset=blk_off + 208])
            | (UInt16(w_ptr[unsafe_offset=blk_off + 209]) << 8)
        )
        var sc_i8 = bitcast[DType.int8](w_ptr[unsafe_offset=blk_off + sc_off])
        var dl = d * Float32(sc_i8)

        var ql8 = w_ptr.unsafe_load[width=8, alignment=8](blk_off + ql_off)
        var qh8 = w_ptr.unsafe_load[width=8, alignment=8](blk_off + qh_off)
        var q_u8 = ((ql8 >> ql_shift) & 0x0F) | (((qh8 >> qh_shift) & 0x03) << 4)
        var w_f32 = (q_u8.cast[DType.float32]() - Float32(32.0)) * dl

        var g0 = warp.sum((w_f32 * xv0).reduce_add())
        var g1 = warp.sum((w_f32 * xv1).reduce_add())
        var g2 = warp.sum((w_f32 * xv2).reduce_add())
        var g3 = warp.sum((w_f32 * xv3).reduce_add())
        if lane == 0:
            tot0 += Float32(xn_ptr[unsafe_offset=row]) / (Float32(1.0) + exp(-g0))
            tot1 += Float32(xn_ptr[unsafe_offset=8192 + row]) / (Float32(1.0) + exp(-g1))
            tot2 += Float32(xn_ptr[unsafe_offset=16384 + row]) / (Float32(1.0) + exp(-g2))
            tot3 += Float32(xn_ptr[unsafe_offset=24576 + row]) / (Float32(1.0) + exp(-g3))

    if lane == 0:
        out_ptr[unsafe_offset=h] = BFloat16(tot0 * Float32(0.25))
        out_ptr[unsafe_offset=2048 + h] = BFloat16(tot1 * Float32(0.25))
        out_ptr[unsafe_offset=4096 + h] = BFloat16(tot2 * Float32(0.25))
        out_ptr[unsafe_offset=6144 + h] = BFloat16(tot3 * Float32(0.25))


def _router_topk8_shgate_swiglu_kernel(
    vals_ptr: Pointer[Float32, MutAnyOrigin],
    ids_ptr: Pointer[Int32, MutAnyOrigin],
    sh_gate_ptr: Pointer[Float32, MutAnyOrigin],
    sh_mid_ptr: Pointer[BFloat16, MutAnyOrigin],
    rsh_ptr: Pointer[BFloat16, MutAnyOrigin],
    cur_ptr: Pointer[BFloat16, MutAnyOrigin],
    sh_w_ptr: Pointer[Float32, MutAnyOrigin],
):
    """Multi-token 1-warp/tok mega-fuse: softmax+top-8 + sh_gate + sh_SwiGLU!
    grid_dim = (M, 1, 1); rsh[M, 1280], cur[M, 2048] -> vals[M*8], ids[M*8], sh_gate[M], sh_mid[M, 512].
    """
    var t = Int(block_idx.x)
    var lane = Int(lane_id())
    var rsh_base = t * 1280
    var cur_base = t * 2048
    var out_k_base = t * 8
    var sh_mid_base = t * 512

    # 1) Softmax + top-8 over 256 router logits
    var v = rsh_ptr.unsafe_load[width=8, alignment=16](rsh_base + lane * 8).cast[DType.float32]()
    var global_max = warp.max(v.reduce_max())
    var ev = exp(v - global_max)
    var probs = ev * (Float32(1.0) / warp.sum(ev.reduce_add()))

    var top_sum = Float32(0.0)
    for k_i in range(8):
        var gmax = warp.max(probs.reduce_max())
        var match_idx = Int32(999)
        comptime for j in range(8):
            if probs[j] == gmax and match_idx == 999:
                match_idx = Int32(lane * 8 + j)
        var win_idx = warp.min(match_idx)
        if lane == (Int(win_idx) >> 3):
            var win_j = Int(win_idx) & 7
            comptime for j in range(8):
                if j == win_j:
                    probs[j] = Float32(-1.0)
        if lane == 0:
            vals_ptr[unsafe_offset=out_k_base + k_i] = gmax
            ids_ptr[unsafe_offset=out_k_base + k_i] = win_idx
            top_sum += gmax

    if lane == 0:
        var inv_top = Float32(1.0) / top_sum
        for k_i in range(8):
            vals_ptr[unsafe_offset=out_k_base + k_i] = vals_ptr[unsafe_offset=out_k_base + k_i] * inv_top

    # 2) Shared-expert gate: sigmoid(dot(cur[t], sh_w))
    var dot = Float32(0.0)
    var k = lane * 8
    while k < 2048:
        var cv = cur_ptr.unsafe_load[width=8, alignment=16](cur_base + k).cast[DType.float32]()
        var wv = sh_w_ptr.unsafe_load[width=8, alignment=16](k)
        dot += (cv * wv).reduce_add()
        k += WARP * 8
    var g_sum = warp.sum(dot)
    if lane == 0:
        sh_gate_ptr[unsafe_offset=t] = Float32(1.0) / (Float32(1.0) + exp(-g_sum))

    # 3) Shared-expert SwiGLU: sh_mid[t, 0..511] = silu(rsh[t, 256..768)) * rsh[t, 768..1280)
    comptime for p in range(2):
        var off = p * 256 + lane * 8
        var gv = rsh_ptr.unsafe_load[width=8, alignment=16](rsh_base + 256 + off).cast[DType.float32]()
        var uv = rsh_ptr.unsafe_load[width=8, alignment=16](rsh_base + 768 + off).cast[DType.float32]()
        var out_v = ((gv / (Float32(1.0) + exp(-gv))) * uv).cast[DType.bfloat16]()
        sh_mid_ptr.unsafe_store[alignment=16](sh_mid_base + off, out_v)


def _moe_q5_k_swiglu_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    wg_ptr: Pointer[UInt8, MutAnyOrigin],
    wu_ptr: Pointer[UInt8, MutAnyOrigin],
    offs_ptr: Pointer[UInt32, MutAnyOrigin],
    ids_ptr: Pointer[Int32, MutAnyOrigin],
    INTER: Int32,
    K: Int32,
    X_ROWS: Int32,
    N_SLOTS: Int32,
):
    """Native Q5_K MoE gate+up+SwiGLU for Layer-40 MTP (blk.40.ffn_{gate,up}_exps are Q5_K!)."""
    var g = Int(block_idx.y)
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * WARPS_PER_BLOCK + warp_id
    var inter_int = Int(INTER)
    if n >= inter_int:
        return

    var t_start = Int(offs_ptr[unsafe_offset=g])
    var t_end = Int(offs_ptr[unsafe_offset=g + 1])
    if t_end <= t_start:
        return

    var e = Int(ids_ptr[unsafe_offset=g])
    var k_int = Int(K)
    var n_blocks = k_int >> 8
    var row_bytes = n_blocks * Q5_K_BLOCK_BYTES
    var row_off = (e * inter_int + n) * row_bytes

    var sub = lane >> 2
    var in_sub = lane & 3
    var k_lane = lane * 8
    var qh_off = 16 + in_sub * 8
    var qs_off = 48 + (sub >> 1) * 32 + in_sub * 8
    var ql_shift = UInt8((sub & 1) * 4)
    var qh_shift = UInt8(sub)
    var sub_lo = sub < 4
    var sh8 = UInt32((sub & 3) * 8)
    var x_rows_i = Int(X_ROWS)
    var n_slots = Int(N_SLOTS)
    var b_mask = n_blocks - 1

    var t = t_start
    while t < t_end:
        var ag = Float32(0.0)
        var au = Float32(0.0)
        var x_row = 0 if x_rows_i == 1 else ((t >> 3) if (x_rows_i * 8 == n_slots) else t)
        var x_base = x_row * k_int
        var b = n & b_mask
        var it = 0
        while it < n_blocks:
            var blk_off = row_off + b * Q5_K_BLOCK_BYTES
            var xv = x_ptr.unsafe_load[width=8, alignment=16](x_base + (b << 8) + k_lane).cast[DType.float32]()
            var x_sum = xv.reduce_add()

            # Gate block
            var hg = bitcast[DType.uint32, 4](wg_ptr.unsafe_load[width=16, alignment=16](blk_off))
            var dg = _f16_from_u16(UInt16(hg[0] & 0xFFFF))
            var dmg = _f16_from_u16(UInt16(hg[0] >> 16))
            var bg_d = (hg[1] >> sh8) & 0xFF
            var bg_m = (hg[2] >> sh8) & 0xFF
            var bg_md = (hg[3] >> sh8) & 0xFF
            var scg = (bg_d & 0x3F) if sub_lo else ((bg_md & 0x0F) | ((bg_d >> 2) & 0x30))
            var mg = (bg_m & 0x3F) if sub_lo else ((bg_md >> 4) | ((bg_m >> 2) & 0x30))
            var qhg = wg_ptr.unsafe_load[width=8, alignment=8](blk_off + qh_off)
            var qsg = wg_ptr.unsafe_load[width=8, alignment=8](blk_off + qs_off)
            var wg_f = (((qsg >> ql_shift) & 0x0F) | (((qhg >> qh_shift) & 0x01) << 4)).cast[DType.float32]()
            ag += (wg_f * xv).reduce_add() * (dg * Float32(scg)) - x_sum * (dmg * Float32(mg))

            # Up block
            var hu = bitcast[DType.uint32, 4](wu_ptr.unsafe_load[width=16, alignment=16](blk_off))
            var du = _f16_from_u16(UInt16(hu[0] & 0xFFFF))
            var dmu = _f16_from_u16(UInt16(hu[0] >> 16))
            var bu_d = (hu[1] >> sh8) & 0xFF
            var bu_m = (hu[2] >> sh8) & 0xFF
            var bu_md = (hu[3] >> sh8) & 0xFF
            var scu = (bu_d & 0x3F) if sub_lo else ((bu_md & 0x0F) | ((bu_d >> 2) & 0x30))
            var mu = (bu_m & 0x3F) if sub_lo else ((bu_md >> 4) | ((bu_m >> 2) & 0x30))
            var qhu = wu_ptr.unsafe_load[width=8, alignment=8](blk_off + qh_off)
            var qsu = wu_ptr.unsafe_load[width=8, alignment=8](blk_off + qs_off)
            var wu_f = (((qsu >> ql_shift) & 0x0F) | (((qhu >> qh_shift) & 0x01) << 4)).cast[DType.float32]()
            au += (wu_f * xv).reduce_add() * (du * Float32(scu)) - x_sum * (dmu * Float32(mu))

            b = (b + 1) & b_mask
            it += 1

        var rg = warp.sum(ag)
        var ru = warp.sum(au)
        if lane == 0:
            out_ptr[unsafe_offset=t * inter_int + n] = BFloat16((rg / (Float32(1.0) + exp(-rg))) * ru)
        t += 1


def _moe_q5_k_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
    offs_ptr: Pointer[UInt32, MutAnyOrigin],
    ids_ptr: Pointer[Int32, MutAnyOrigin],
    N: Int32,
    K: Int32,
):
    """Native Q5_K MoE down projection for Layer-40 MTP (blk.40.ffn_down_exps is Q5_K!)."""
    var g = Int(block_idx.y)
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * WARPS_PER_BLOCK + warp_id
    var n_int = Int(N)
    if n >= n_int:
        return

    var t_start = Int(offs_ptr[unsafe_offset=g])
    var t_end = Int(offs_ptr[unsafe_offset=g + 1])
    if t_end <= t_start:
        return

    var e = Int(ids_ptr[unsafe_offset=g])
    var k_int = Int(K)
    var n_blocks = k_int >> 8
    var row_bytes = n_blocks * Q5_K_BLOCK_BYTES
    var row_off = (e * n_int + n) * row_bytes

    var sub = lane >> 2
    var in_sub = lane & 3
    var k_lane = lane * 8
    var qh_off = 16 + in_sub * 8
    var qs_off = 48 + (sub >> 1) * 32 + in_sub * 8
    var ql_shift = UInt8((sub & 1) * 4)
    var qh_shift = UInt8(sub)
    var sub_lo = sub < 4
    var sh8 = UInt32((sub & 3) * 8)
    var b_mask = n_blocks - 1

    var t = t_start
    while t < t_end:
        var acc = Float32(0.0)
        var x_base = t * k_int
        var b = n & b_mask
        var it = 0
        while it < n_blocks:
            var blk_off = row_off + b * Q5_K_BLOCK_BYTES
            var h4 = bitcast[DType.uint32, 4](w_ptr.unsafe_load[width=16, alignment=16](blk_off))
            var d = _f16_from_u16(UInt16(h4[0] & 0xFFFF))
            var dmin = _f16_from_u16(UInt16(h4[0] >> 16))
            var b_d = (h4[1] >> sh8) & 0xFF
            var b_m = (h4[2] >> sh8) & 0xFF
            var b_md = (h4[3] >> sh8) & 0xFF
            var sc = (b_d & 0x3F) if sub_lo else ((b_md & 0x0F) | ((b_d >> 2) & 0x30))
            var m = (b_m & 0x3F) if sub_lo else ((b_md >> 4) | ((b_m >> 2) & 0x30))
            var qh8 = w_ptr.unsafe_load[width=8, alignment=8](blk_off + qh_off)
            var qs8 = w_ptr.unsafe_load[width=8, alignment=8](blk_off + qs_off)
            var w_f32 = (((qs8 >> ql_shift) & 0x0F) | (((qh8 >> qh_shift) & 0x01) << 4)).cast[DType.float32]()
            var xv = x_ptr.unsafe_load[width=8, alignment=16](x_base + (b << 8) + k_lane).cast[DType.float32]()
            acc += (w_f32 * xv).reduce_add() * (d * Float32(sc)) - xv.reduce_add() * (dmin * Float32(m))
            b = (b + 1) & b_mask
            it += 1
        var res = warp.sum(acc)
        if lane == 0:
            out_ptr[unsafe_offset=t * n_int + n] = BFloat16(res)
        t += 1


@register("grouped_matmul_q5_k_swiglu")
struct GroupedMatmulQ5KSwiGLU:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        X: Input & Tensor & TileTensorable,
        WG: Input & Tensor & TileTensorable,
        WU: Input & Tensor & TileTensorable,
        O: Input & Tensor & TileTensorable,
        I: Input & Tensor & TileTensorable,
    ](
        output: Z, hidden_states: X, w_gate: WG, w_up: WU,
        expert_start_indices: O, expert_ids: I, ctx: DeviceContext,
    ) raises where (
        Z.dtype == DType.bfloat16 and X.dtype == DType.bfloat16
        and WG.dtype == DType.uint8 and WU.dtype == DType.uint8
        and O.dtype == DType.uint32 and I.dtype == DType.int32
    ):
        var out_tt = output.to_tile_tensor()
        var x_tt = hidden_states.to_tile_tensor()
        var wg_tt = w_gate.to_tile_tensor()
        var wu_tt = w_up.to_tile_tensor()
        var o_tt = expert_start_indices.to_tile_tensor()
        var i_tt = expert_ids.to_tile_tensor()
        var inter = Int(out_tt.dim[1]())
        var K = Int(x_tt.dim[1]())
        var x_rows = Int(x_tt.dim[0]())
        var n_active = Int(i_tt.dim[0]())
        var grid_x = (inter + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK
        ctx.enqueue_function[_moe_q5_k_swiglu_kernel](
            out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), wg_tt.unsafe_ptr(), wu_tt.unsafe_ptr(),
            o_tt.unsafe_ptr(), i_tt.unsafe_ptr(), Int32(inter), Int32(K), Int32(x_rows), Int32(n_active),
            grid_dim=(grid_x, n_active, 1), block_dim=(BLOCK_THREADS, 1, 1),
        )


@register("grouped_matmul_q5_k")
struct GroupedMatmulQ5K:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        X: Input & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
        O: Input & Tensor & TileTensorable,
        I: Input & Tensor & TileTensorable,
    ](
        output: Z, hidden_states: X, weight: W,
        expert_start_indices: O, expert_ids: I, ctx: DeviceContext,
    ) raises where (
        Z.dtype == DType.bfloat16 and X.dtype == DType.bfloat16
        and W.dtype == DType.uint8 and O.dtype == DType.uint32 and I.dtype == DType.int32
    ):
        var out_tt = output.to_tile_tensor()
        var x_tt = hidden_states.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var o_tt = expert_start_indices.to_tile_tensor()
        var i_tt = expert_ids.to_tile_tensor()
        var N = Int(out_tt.dim[1]())
        var K = Int(x_tt.dim[1]())
        var n_active = Int(i_tt.dim[0]())
        var grid_x = (N + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK
        ctx.enqueue_function[_moe_q5_k_kernel](
            out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), w_tt.unsafe_ptr(),
            o_tt.unsafe_ptr(), i_tt.unsafe_ptr(), Int32(N), Int32(K),
            grid_dim=(grid_x, n_active, 1), block_dim=(BLOCK_THREADS, 1, 1),
        )


@register("qwen4_hc_up_q6k_collapse")
struct Qwen4HCUpQ6KCollapse:
    @staticmethod
    def execute[
        O: Output & Tensor & TileTensorable,
        XN: Input & Tensor & TileTensorable,
        LO: Input & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
    ](output: O, xn: XN, lo_silu: LO, weight: W, ctx: DeviceContext) raises where (
        O.dtype == DType.bfloat16
        and XN.dtype == DType.bfloat16
        and LO.dtype == DType.bfloat16
        and W.dtype == DType.uint8
    ):
        var o_tt = output.to_tile_tensor()
        var xn_tt = xn.to_tile_tensor()
        var lo_tt = lo_silu.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var M = Int(o_tt.dim[0]())
        if M == 3:
            ctx.enqueue_function[_hc_up_q6k_collapse_m3_kernel](
                o_tt.unsafe_ptr(), xn_tt.unsafe_ptr(), lo_tt.unsafe_ptr(), w_tt.unsafe_ptr(),
                grid_dim=(2048 // LIN_WARPS_PER_BLOCK, 1, 1), block_dim=(LIN_BLOCK_THREADS, 1, 1),
            )
            return
        if M == 4:
            ctx.enqueue_function[_hc_up_q6k_collapse_m4_kernel](
                o_tt.unsafe_ptr(), xn_tt.unsafe_ptr(), lo_tt.unsafe_ptr(), w_tt.unsafe_ptr(),
                grid_dim=(2048 // LIN_WARPS_PER_BLOCK, 1, 1), block_dim=(LIN_BLOCK_THREADS, 1, 1),
            )
            return
        ctx.enqueue_function[_hc_up_q6k_collapse_kernel](
            o_tt.unsafe_ptr(), xn_tt.unsafe_ptr(), lo_tt.unsafe_ptr(), w_tt.unsafe_ptr(),
            grid_dim=(2048 // LIN_WARPS_PER_BLOCK, M, 1), block_dim=(LIN_BLOCK_THREADS, 1, 1),
        )


@register("qwen4_router_topk8_shgate")
struct Qwen4RouterTopK8ShGate:
    @staticmethod
    def execute[
        V: Output & Tensor & TileTensorable,
        I: Output & Tensor & TileTensorable,
        G: Output & Tensor & TileTensorable,
        SM: Output & Tensor & TileTensorable,
        L: Input & Tensor & TileTensorable,
        C: Input & Tensor & TileTensorable,
        SW: Input & Tensor & TileTensorable,
    ](
        top_vals: V,
        top_ids: I,
        sh_gate: G,
        sh_mid: SM,
        rsh: L,
        cur: C,
        sh_gate_w: SW,
        ctx: DeviceContext,
    ) raises where (
        V.dtype == DType.float32
        and I.dtype == DType.int32
        and G.dtype == DType.float32
        and SM.dtype == DType.bfloat16
        and L.dtype == DType.bfloat16
        and C.dtype == DType.bfloat16
        and SW.dtype == DType.float32
    ):
        var v_tt = top_vals.to_tile_tensor()
        var i_tt = top_ids.to_tile_tensor()
        var g_tt = sh_gate.to_tile_tensor()
        var sm_tt = sh_mid.to_tile_tensor()
        var l_tt = rsh.to_tile_tensor()
        var c_tt = cur.to_tile_tensor()
        var sw_tt = sh_gate_w.to_tile_tensor()
        var M = Int(c_tt.dim[0]())
        ctx.enqueue_function[_router_topk8_shgate_swiglu_kernel](
            v_tt.unsafe_ptr(), i_tt.unsafe_ptr(), g_tt.unsafe_ptr(), sm_tt.unsafe_ptr(),
            l_tt.unsafe_ptr(), c_tt.unsafe_ptr(), sw_tt.unsafe_ptr(),
            grid_dim=(M, 1, 1), block_dim=(WARP, 1, 1),
        )
