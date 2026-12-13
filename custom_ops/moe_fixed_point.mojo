"""Custom Mojo 1.4 fixed-point W8A16 (INT8) and W4A16 (INT4) MoE grouped matmul ops (v2).

Iteration v2 optimizations over v1:
  1. Explicit 128-bit / 64-bit aligned vector loads (alignment=16 for W8A16 & BF16 activations,
     alignment=8 for W4A16 packed bytes) -> emits single global_load_dwordx4 / ld.global.v4.u32!
  2. 16 weights per lane (width=16 for INT8, width=8 bytes = 16 nibbles for INT4):
     - Each wave32 covers 512 K-elements in ONE iteration!
       * Qwen4 down_proj (K=512): 1 single iteration, zero loop overhead!
       * Qwen4 gate_up_proj (K=2048): 4 iterations!
     - Since group_size=32, all 16 weights in a lane STILL share ONE exact scale (k >> 5)!
  3. Fused `grouped_matmul_int8_w8a16_swiglu`: computes gate & up projections AND silu(gate)*up
     inside registers, cutting intermediate VRAM write+read and an entire kernel launch!
"""

from extensibility import Input, Output, Tensor, TileTensorable, register
from max.gpu import block_idx, lane_id, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import warp
from std.math import exp
from std.memory import Pointer


comptime WARP = 32
comptime WARPS_PER_BLOCK = 4
comptime BLOCK_THREADS = WARP * WARPS_PER_BLOCK


def _moe_w8a16_v2_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[Int8, MutAnyOrigin],
    s_ptr: Pointer[BFloat16, MutAnyOrigin],
    offs_ptr: Pointer[UInt32, MutAnyOrigin],
    ids_ptr: Pointer[Int32, MutAnyOrigin],
    N: Int32,
    K: Int32,
):
    var g = Int(block_idx.y)
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * WARPS_PER_BLOCK + warp_id
    if n >= Int(N):
        return

    var t_start = Int(offs_ptr[unsafe_offset=g])
    var t_end = Int(offs_ptr[unsafe_offset=g + 1])
    if t_end <= t_start:
        return

    var e = Int(ids_ptr[unsafe_offset=g])
    var k_int = Int(K)
    var n_int = Int(N)
    var n_groups = k_int >> 5  # K // 32

    var w_row_base = (e * n_int + n) * k_int
    var s_row_base = (e * n_int + n) * n_groups

    # 16 INT8 weights per lane = 128-bit coalesced load; 32 lanes = 512 K-elements/step
    var t = t_start
    while t + 4 <= t_end:
        var acc0 = Float32(0.0)
        var acc1 = Float32(0.0)
        var acc2 = Float32(0.0)
        var acc3 = Float32(0.0)
        var x0_base = t * k_int
        var x1_base = (t + 1) * k_int
        var x2_base = (t + 2) * k_int
        var x3_base = (t + 3) * k_int

        var k = lane * 16
        while k < k_int:
            var w_vec = w_ptr.unsafe_load[width=16, alignment=16](w_row_base + k).cast[DType.float32]()
            var sc = Float32(s_ptr[unsafe_offset=s_row_base + (k >> 5)])
            var ws = w_vec * sc

            var x0 = x_ptr.unsafe_load[width=16, alignment=16](x0_base + k).cast[DType.float32]()
            var x1 = x_ptr.unsafe_load[width=16, alignment=16](x1_base + k).cast[DType.float32]()
            var x2 = x_ptr.unsafe_load[width=16, alignment=16](x2_base + k).cast[DType.float32]()
            var x3 = x_ptr.unsafe_load[width=16, alignment=16](x3_base + k).cast[DType.float32]()

            acc0 += (ws * x0).reduce_add()
            acc1 += (ws * x1).reduce_add()
            acc2 += (ws * x2).reduce_add()
            acc3 += (ws * x3).reduce_add()
            k += WARP * 16

        var r0 = warp.sum(acc0)
        var r1 = warp.sum(acc1)
        var r2 = warp.sum(acc2)
        var r3 = warp.sum(acc3)
        if lane == 0:
            out_ptr[unsafe_offset=t * n_int + n] = BFloat16(r0)
            out_ptr[unsafe_offset=(t + 1) * n_int + n] = BFloat16(r1)
            out_ptr[unsafe_offset=(t + 2) * n_int + n] = BFloat16(r2)
            out_ptr[unsafe_offset=(t + 3) * n_int + n] = BFloat16(r3)
        t += 4

    while t < t_end:
        var acc = Float32(0.0)
        var x_base = t * k_int
        var k = lane * 16
        while k < k_int:
            var w_vec = w_ptr.unsafe_load[width=16, alignment=16](w_row_base + k).cast[DType.float32]()
            var sc = Float32(s_ptr[unsafe_offset=s_row_base + (k >> 5)])
            var x_vec = x_ptr.unsafe_load[width=16, alignment=16](x_base + k).cast[DType.float32]()
            acc += (w_vec * x_vec).reduce_add() * sc
            k += WARP * 16
        var res = warp.sum(acc)
        if lane == 0:
            out_ptr[unsafe_offset=t * n_int + n] = BFloat16(res)
        t += 1


def _moe_w8a16_swiglu_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[Int8, MutAnyOrigin],
    s_ptr: Pointer[BFloat16, MutAnyOrigin],
    offs_ptr: Pointer[UInt32, MutAnyOrigin],
    ids_ptr: Pointer[Int32, MutAnyOrigin],
    INTER: Int32,
    K: Int32,
):
    """Fused W8A16 gate_up_proj [E, 2*INTER, K] + SwiGLU -> [total, INTER].
    Reads x ONCE for both gate and up rows, applies silu(gate)*up in registers!
    """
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
    var n2_int = inter_int * 2
    var n_groups = k_int >> 5

    var wg_row = (e * n2_int + n) * k_int
    var wu_row = (e * n2_int + inter_int + n) * k_int
    var sg_row = (e * n2_int + n) * n_groups
    var su_row = (e * n2_int + inter_int + n) * n_groups

    var t = t_start
    while t + 4 <= t_end:
        var g0 = Float32(0.0); var g1 = Float32(0.0); var g2 = Float32(0.0); var g3 = Float32(0.0)
        var u0 = Float32(0.0); var u1 = Float32(0.0); var u2 = Float32(0.0); var u3 = Float32(0.0)
        var x0_base = t * k_int
        var x1_base = (t + 1) * k_int
        var x2_base = (t + 2) * k_int
        var x3_base = (t + 3) * k_int

        var k = lane * 16
        while k < k_int:
            var wg = w_ptr.unsafe_load[width=16, alignment=16](wg_row + k).cast[DType.float32]()
            var sg = Float32(s_ptr[unsafe_offset=sg_row + (k >> 5)])
            var wgs = wg * sg

            var wu = w_ptr.unsafe_load[width=16, alignment=16](wu_row + k).cast[DType.float32]()
            var su = Float32(s_ptr[unsafe_offset=su_row + (k >> 5)])
            var wus = wu * su

            var x0 = x_ptr.unsafe_load[width=16, alignment=16](x0_base + k).cast[DType.float32]()
            var x1 = x_ptr.unsafe_load[width=16, alignment=16](x1_base + k).cast[DType.float32]()
            var x2 = x_ptr.unsafe_load[width=16, alignment=16](x2_base + k).cast[DType.float32]()
            var x3 = x_ptr.unsafe_load[width=16, alignment=16](x3_base + k).cast[DType.float32]()

            g0 += (wgs * x0).reduce_add(); u0 += (wus * x0).reduce_add()
            g1 += (wgs * x1).reduce_add(); u1 += (wus * x1).reduce_add()
            g2 += (wgs * x2).reduce_add(); u2 += (wus * x2).reduce_add()
            g3 += (wgs * x3).reduce_add(); u3 += (wus * x3).reduce_add()
            k += WARP * 16

        var rg0 = warp.sum(g0); var ru0 = warp.sum(u0)
        var rg1 = warp.sum(g1); var ru1 = warp.sum(u1)
        var rg2 = warp.sum(g2); var ru2 = warp.sum(u2)
        var rg3 = warp.sum(g3); var ru3 = warp.sum(u3)
        if lane == 0:
            out_ptr[unsafe_offset=t * inter_int + n] = BFloat16((rg0 / (Float32(1.0) + exp(-rg0))) * ru0)
            out_ptr[unsafe_offset=(t + 1) * inter_int + n] = BFloat16((rg1 / (Float32(1.0) + exp(-rg1))) * ru1)
            out_ptr[unsafe_offset=(t + 2) * inter_int + n] = BFloat16((rg2 / (Float32(1.0) + exp(-rg2))) * ru2)
            out_ptr[unsafe_offset=(t + 3) * inter_int + n] = BFloat16((rg3 / (Float32(1.0) + exp(-rg3))) * ru3)
        t += 4

    while t < t_end:
        var ag = Float32(0.0)
        var au = Float32(0.0)
        var x_base = t * k_int
        var k = lane * 16
        while k < k_int:
            var wg = w_ptr.unsafe_load[width=16, alignment=16](wg_row + k).cast[DType.float32]()
            var sg = Float32(s_ptr[unsafe_offset=sg_row + (k >> 5)])
            var wu = w_ptr.unsafe_load[width=16, alignment=16](wu_row + k).cast[DType.float32]()
            var su = Float32(s_ptr[unsafe_offset=su_row + (k >> 5)])
            var xv = x_ptr.unsafe_load[width=16, alignment=16](x_base + k).cast[DType.float32]()
            ag += (wg * xv).reduce_add() * sg
            au += (wu * xv).reduce_add() * su
            k += WARP * 16
        var rg = warp.sum(ag)
        var ru = warp.sum(au)
        if lane == 0:
            out_ptr[unsafe_offset=t * inter_int + n] = BFloat16((rg / (Float32(1.0) + exp(-rg))) * ru)
        t += 1


def _moe_w4a16_v2_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
    s_ptr: Pointer[BFloat16, MutAnyOrigin],
    offs_ptr: Pointer[UInt32, MutAnyOrigin],
    ids_ptr: Pointer[Int32, MutAnyOrigin],
    N: Int32,
    K: Int32,
):
    """W4A16 v2: 8 packed bytes = 16 INT4 weights per lane (64-bit aligned load).
    Split-half 16-elem packing: byte[0..7] lo nib = elem 0..7, hi nib = elem 8..15.
    """
    var g = Int(block_idx.y)
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * WARPS_PER_BLOCK + warp_id
    if n >= Int(N):
        return

    var t_start = Int(offs_ptr[unsafe_offset=g])
    var t_end = Int(offs_ptr[unsafe_offset=g + 1])
    if t_end <= t_start:
        return

    var e = Int(ids_ptr[unsafe_offset=g])
    var k_int = Int(K)
    var k_half = k_int >> 1
    var n_int = Int(N)
    var n_groups = k_int >> 5

    var w_row_base = (e * n_int + n) * k_half
    var s_row_base = (e * n_int + n) * n_groups

    var t = t_start
    while t + 4 <= t_end:
        var acc0 = Float32(0.0)
        var acc1 = Float32(0.0)
        var acc2 = Float32(0.0)
        var acc3 = Float32(0.0)
        var x0_base = t * k_int
        var x1_base = (t + 1) * k_int
        var x2_base = (t + 2) * k_int
        var x3_base = (t + 3) * k_int

        var k = lane * 16
        while k < k_int:
            var packed = w_ptr.unsafe_load[width=8, alignment=8](w_row_base + (k >> 1))
            var lo = (packed & 0x0F).cast[DType.float32]() - Float32(8.0)
            var hi = ((packed >> 4) & 0x0F).cast[DType.float32]() - Float32(8.0)
            var sc = Float32(s_ptr[unsafe_offset=s_row_base + (k >> 5)])
            var w_lo = lo * sc
            var w_hi = hi * sc

            var x0_lo = x_ptr.unsafe_load[width=8, alignment=16](x0_base + k).cast[DType.float32]()
            var x0_hi = x_ptr.unsafe_load[width=8, alignment=16](x0_base + k + 8).cast[DType.float32]()
            var x1_lo = x_ptr.unsafe_load[width=8, alignment=16](x1_base + k).cast[DType.float32]()
            var x1_hi = x_ptr.unsafe_load[width=8, alignment=16](x1_base + k + 8).cast[DType.float32]()
            var x2_lo = x_ptr.unsafe_load[width=8, alignment=16](x2_base + k).cast[DType.float32]()
            var x2_hi = x_ptr.unsafe_load[width=8, alignment=16](x2_base + k + 8).cast[DType.float32]()
            var x3_lo = x_ptr.unsafe_load[width=8, alignment=16](x3_base + k).cast[DType.float32]()
            var x3_hi = x_ptr.unsafe_load[width=8, alignment=16](x3_base + k + 8).cast[DType.float32]()

            acc0 += (w_lo * x0_lo + w_hi * x0_hi).reduce_add()
            acc1 += (w_lo * x1_lo + w_hi * x1_hi).reduce_add()
            acc2 += (w_lo * x2_lo + w_hi * x2_hi).reduce_add()
            acc3 += (w_lo * x3_lo + w_hi * x3_hi).reduce_add()
            k += WARP * 16

        var r0 = warp.sum(acc0)
        var r1 = warp.sum(acc1)
        var r2 = warp.sum(acc2)
        var r3 = warp.sum(acc3)
        if lane == 0:
            out_ptr[unsafe_offset=t * n_int + n] = BFloat16(r0)
            out_ptr[unsafe_offset=(t + 1) * n_int + n] = BFloat16(r1)
            out_ptr[unsafe_offset=(t + 2) * n_int + n] = BFloat16(r2)
            out_ptr[unsafe_offset=(t + 3) * n_int + n] = BFloat16(r3)
        t += 4

    while t < t_end:
        var acc = Float32(0.0)
        var x_base = t * k_int
        var k = lane * 16
        while k < k_int:
            var packed = w_ptr.unsafe_load[width=8, alignment=8](w_row_base + (k >> 1))
            var lo = (packed & 0x0F).cast[DType.float32]() - Float32(8.0)
            var hi = ((packed >> 4) & 0x0F).cast[DType.float32]() - Float32(8.0)
            var sc = Float32(s_ptr[unsafe_offset=s_row_base + (k >> 5)])
            var x_lo = x_ptr.unsafe_load[width=8, alignment=16](x_base + k).cast[DType.float32]()
            var x_hi = x_ptr.unsafe_load[width=8, alignment=16](x_base + k + 8).cast[DType.float32]()
            acc += (lo * x_lo + hi * x_hi).reduce_add() * sc
            k += WARP * 16
        var res = warp.sum(acc)
        if lane == 0:
            out_ptr[unsafe_offset=t * n_int + n] = BFloat16(res)
        t += 1


@register("grouped_matmul_int8_w8a16")
struct GroupedMatmulInt8W8A16:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        X: Input & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
        O: Input & Tensor & TileTensorable,
        I: Input & Tensor & TileTensorable,
    ](
        output: Z,
        hidden_states: X,
        weight: W,
        scales: S,
        expert_start_indices: O,
        expert_ids: I,
        ctx: DeviceContext,
    ) raises where (
        Z.dtype == DType.bfloat16
        and X.dtype == DType.bfloat16
        and W.dtype == DType.int8
        and S.dtype == DType.bfloat16
        and O.dtype == DType.uint32
        and I.dtype == DType.int32
    ):
        var out_tt = output.to_tile_tensor()
        var x_tt = hidden_states.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var s_tt = scales.to_tile_tensor()
        var o_tt = expert_start_indices.to_tile_tensor()
        var i_tt = expert_ids.to_tile_tensor()

        var N = Int(w_tt.dim[1]())
        var K = Int(w_tt.dim[2]())
        var n_active = Int(i_tt.dim[0]())

        var grid_x = (N + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK
        ctx.enqueue_function[_moe_w8a16_v2_kernel](
            out_tt.unsafe_ptr(),
            x_tt.unsafe_ptr(),
            w_tt.unsafe_ptr(),
            s_tt.unsafe_ptr(),
            o_tt.unsafe_ptr(),
            i_tt.unsafe_ptr(),
            Int32(N),
            Int32(K),
            grid_dim=(grid_x, n_active, 1),
            block_dim=(BLOCK_THREADS, 1, 1),
        )


@register("grouped_matmul_int8_w8a16_swiglu")
struct GroupedMatmulInt8W8A16SwiGLU:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        X: Input & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
        O: Input & Tensor & TileTensorable,
        I: Input & Tensor & TileTensorable,
    ](
        output: Z,
        hidden_states: X,
        weight: W,
        scales: S,
        expert_start_indices: O,
        expert_ids: I,
        ctx: DeviceContext,
    ) raises where (
        Z.dtype == DType.bfloat16
        and X.dtype == DType.bfloat16
        and W.dtype == DType.int8
        and S.dtype == DType.bfloat16
        and O.dtype == DType.uint32
        and I.dtype == DType.int32
    ):
        var out_tt = output.to_tile_tensor()
        var x_tt = hidden_states.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var s_tt = scales.to_tile_tensor()
        var o_tt = expert_start_indices.to_tile_tensor()
        var i_tt = expert_ids.to_tile_tensor()

        var inter = Int(out_tt.dim[1]())
        var K = Int(w_tt.dim[2]())
        var n_active = Int(i_tt.dim[0]())

        var grid_x = (inter + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK
        ctx.enqueue_function[_moe_w8a16_swiglu_kernel](
            out_tt.unsafe_ptr(),
            x_tt.unsafe_ptr(),
            w_tt.unsafe_ptr(),
            s_tt.unsafe_ptr(),
            o_tt.unsafe_ptr(),
            i_tt.unsafe_ptr(),
            Int32(inter),
            Int32(K),
            grid_dim=(grid_x, n_active, 1),
            block_dim=(BLOCK_THREADS, 1, 1),
        )


@register("grouped_matmul_int4_w4a16")
struct GroupedMatmulInt4W4A16:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        X: Input & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
        O: Input & Tensor & TileTensorable,
        I: Input & Tensor & TileTensorable,
    ](
        output: Z,
        hidden_states: X,
        weight: W,
        scales: S,
        expert_start_indices: O,
        expert_ids: I,
        ctx: DeviceContext,
    ) raises where (
        Z.dtype == DType.bfloat16
        and X.dtype == DType.bfloat16
        and W.dtype == DType.uint8
        and S.dtype == DType.bfloat16
        and O.dtype == DType.uint32
        and I.dtype == DType.int32
    ):
        var out_tt = output.to_tile_tensor()
        var x_tt = hidden_states.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var s_tt = scales.to_tile_tensor()
        var o_tt = expert_start_indices.to_tile_tensor()
        var i_tt = expert_ids.to_tile_tensor()

        var N = Int(w_tt.dim[1]())
        var K = Int(x_tt.dim[1]())
        var n_active = Int(i_tt.dim[0]())

        var grid_x = (N + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK
        ctx.enqueue_function[_moe_w4a16_v2_kernel](
            out_tt.unsafe_ptr(),
            x_tt.unsafe_ptr(),
            w_tt.unsafe_ptr(),
            s_tt.unsafe_ptr(),
            o_tt.unsafe_ptr(),
            i_tt.unsafe_ptr(),
            Int32(N),
            Int32(K),
            grid_dim=(grid_x, n_active, 1),
            block_dim=(BLOCK_THREADS, 1, 1),
        )
