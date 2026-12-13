"""Custom Mojo 1.4 fixed-point W8A16 (INT8) and W4A16 (INT4) dense linear + dequant ops.

Ops registered:
  - `linear_int8_w8a16`  : Y[M, N] = X[M, K] @ dequant(W_i8[N, K], S[N, K//32]).T  (fast decode M<=8)
  - `linear_int4_w4a16`  : Y[M, N] = X[M, K] @ dequant(W_u4[N, K//2], S[N, K//32]).T (fast decode M<=8)
  - `dequant_int8_bf16`  : W_bf16[N, K] = dequant(W_i8[N, K], S[N, K//32])           (for WMMA prefill M>8)
  - `dequant_int4_bf16`  : W_bf16[N, K] = dequant(W_u4[N, K//2], S[N, K//32])        (for WMMA prefill M>8)
"""

from extensibility import Input, Output, Tensor, TileTensorable, register
from max.gpu import barrier, block_dim, block_idx, lane_id, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from std.memory import Pointer, stack_allocation


comptime WARP = 32
comptime WARPS_PER_BLOCK = 4
comptime BLOCK_THREADS = WARP * WARPS_PER_BLOCK
comptime TILE_M = 4


def _linear_w8a16_m1_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[Int8, MutAnyOrigin],
    s_ptr: Pointer[BFloat16, MutAnyOrigin],
    N: Int32,
    K: Int32,
):
    """Dedicated ultra-low-VGPR M=1 W8A16 decode kernel with 512B channel-swizzle!
    Breaks RDNA 3.5 power-of-2 DRAM/L2 channel camping (K=2048/4096/8192) with ZERO padding!
    """
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * WARPS_PER_BLOCK + warp_id
    var n_int = Int(N)
    if n >= n_int:
        return

    var k_int = Int(K)
    var w_row = n * k_int
    var s_row = n * (k_int >> 5)

    var acc = Float32(0.0)
    var n_chunks = k_int >> 9
    if (k_int & 511) == 0 and n_chunks > 1 and (n_chunks & (n_chunks - 1)) == 0:
        var mask = n_chunks - 1
        var chunk = n & mask
        var it = 0
        while it < n_chunks:
            var k = (chunk << 9) + lane * 16
            var w_vec = w_ptr.unsafe_load[width=16, alignment=16](w_row + k).cast[DType.float32]()
            var sc = Float32(s_ptr[unsafe_offset=s_row + (k >> 5)])
            var xv = x_ptr.unsafe_load[width=16, alignment=16](k).cast[DType.float32]()
            acc += (w_vec * xv).reduce_add() * sc
            chunk = (chunk + 1) & mask
            it += 1
    else:
        var k = lane * 16
        while k < k_int:
            var w_vec = w_ptr.unsafe_load[width=16, alignment=16](w_row + k).cast[DType.float32]()
            var sc = Float32(s_ptr[unsafe_offset=s_row + (k >> 5)])
            var xv = x_ptr.unsafe_load[width=16, alignment=16](k).cast[DType.float32]()
            acc += (w_vec * xv).reduce_add() * sc
            k += WARP * 16

    var res = warp.sum(acc)
    if lane == 0:
        out_ptr[unsafe_offset=n] = BFloat16(res)


def _linear_w8a16_m3_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[Int8, MutAnyOrigin],
    s_ptr: Pointer[BFloat16, MutAnyOrigin],
    N: Int32,
    K: Int32,
):
    """Dedicated M=3 (MTP verify!) W8A16 kernel: reads W ONCE for all 3 tokens + 512B swizzle!"""
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * WARPS_PER_BLOCK + warp_id
    var n_int = Int(N)
    if n >= n_int:
        return

    var k_int = Int(K)
    var w_row = n * k_int
    var s_row = n * (k_int >> 5)

    var acc0 = Float32(0.0)
    var acc1 = Float32(0.0)
    var acc2 = Float32(0.0)
    # Use width=8 loop (256B chunks -> <= 48 VGPRs, 100% RDNA 3.5 max occupancy + channel swizzle!)
    var n_chunks = k_int >> 8
    if (k_int & 255) == 0 and n_chunks > 1 and (n_chunks & (n_chunks - 1)) == 0:
        var mask = n_chunks - 1
        var chunk = n & mask
        var it = 0
        while it < n_chunks:
            var k = (chunk << 8) + lane * 8
            var sc = Float32(s_ptr[unsafe_offset=s_row + (k >> 5)])
            var ws = w_ptr.unsafe_load[width=8, alignment=8](w_row + k).cast[DType.float32]() * sc
            acc0 += (ws * x_ptr.unsafe_load[width=8, alignment=16](k).cast[DType.float32]()).reduce_add()
            acc1 += (ws * x_ptr.unsafe_load[width=8, alignment=16](k_int + k).cast[DType.float32]()).reduce_add()
            acc2 += (ws * x_ptr.unsafe_load[width=8, alignment=16](2 * k_int + k).cast[DType.float32]()).reduce_add()
            chunk = (chunk + 1) & mask
            it += 1
    else:
        var k = lane * 8
        while k < k_int:
            var sc = Float32(s_ptr[unsafe_offset=s_row + (k >> 5)])
            var ws = w_ptr.unsafe_load[width=8, alignment=8](w_row + k).cast[DType.float32]() * sc
            acc0 += (ws * x_ptr.unsafe_load[width=8, alignment=16](k).cast[DType.float32]()).reduce_add()
            acc1 += (ws * x_ptr.unsafe_load[width=8, alignment=16](k_int + k).cast[DType.float32]()).reduce_add()
            acc2 += (ws * x_ptr.unsafe_load[width=8, alignment=16](2 * k_int + k).cast[DType.float32]()).reduce_add()
            k += WARP * 8

    var r0 = warp.sum(acc0)
    var r1 = warp.sum(acc1)
    var r2 = warp.sum(acc2)
    if lane == 0:
        out_ptr[unsafe_offset=n] = BFloat16(r0)
        out_ptr[unsafe_offset=n_int + n] = BFloat16(r1)
        out_ptr[unsafe_offset=2 * n_int + n] = BFloat16(r2)


def _linear_w8a16_m1_splitk_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[Int8, MutAnyOrigin],
    s_ptr: Pointer[BFloat16, MutAnyOrigin],
    N: Int32,
    K: Int32,
):
    """4-warps-per-row Split-K M=1 W8A16 decode kernel with 512B channel-swizzle (K >= 4096)."""
    var n = Int(block_idx.x)
    var wid = Int(thread_idx.x) >> 5
    var lane = Int(lane_id())
    var k_int = Int(K)
    var w_row = n * k_int
    var s_row = n * (k_int >> 5)

    var red_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()

    var acc = Float32(0.0)
    var n_chunks = k_int >> 9
    if (k_int & 2047) == 0 and (n_chunks & (n_chunks - 1)) == 0:
        var mask = n_chunks - 1
        var iters = n_chunks >> 2
        var chunk = (n + wid * iters) & mask
        var it = 0
        while it < iters:
            var k = (chunk << 9) + lane * 16
            var w_vec = w_ptr.unsafe_load[width=16, alignment=16](w_row + k).cast[DType.float32]()
            var sc = Float32(s_ptr[unsafe_offset=s_row + (k >> 5)])
            var xv = x_ptr.unsafe_load[width=16, alignment=16](k).cast[DType.float32]()
            acc += (w_vec * xv).reduce_add() * sc
            chunk = (chunk + 1) & mask
            it += 1
    else:
        var k = (wid * WARP + lane) * 16
        while k < k_int:
            var w_vec = w_ptr.unsafe_load[width=16, alignment=16](w_row + k).cast[DType.float32]()
            var sc = Float32(s_ptr[unsafe_offset=s_row + (k >> 5)])
            var xv = x_ptr.unsafe_load[width=16, alignment=16](k).cast[DType.float32]()
            acc += (w_vec * xv).reduce_add() * sc
            k += BLOCK_THREADS * 16

    var ws = warp.sum(acc)
    if lane == 0:
        red_smem[unsafe_offset=wid] = ws
    barrier()
    if thread_idx.x == 0:
        out_ptr[unsafe_offset=n] = BFloat16(
            red_smem[unsafe_offset=0] + red_smem[unsafe_offset=1]
            + red_smem[unsafe_offset=2] + red_smem[unsafe_offset=3]
        )


def _linear_w8a16_decode_2row_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[Int8, MutAnyOrigin],
    s_ptr: Pointer[BFloat16, MutAnyOrigin],
    N: Int32,
    K: Int32,
):
    """Optimized M=1 decode W8A16: 2 output rows per wave32!
    - Shares every x_vec load across 2 weight rows (halves L1 activation traffic!)
    - Keeps 2 independent global weight loads in flight per wave (hides LPDDR5X latency!)
    - Automatically uses width=8 when K < 512 (e.g. hc_up K=256 -> 100% lane utilization!).
    """
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n0 = (Int(block_idx.x) * WARPS_PER_BLOCK + warp_id) * 2
    var n_int = Int(N)
    if n0 >= n_int:
        return
    var has_n1 = (n0 + 1) < n_int

    var k_int = Int(K)
    var n_groups = k_int >> 5
    var w_row0 = n0 * k_int
    var s_row0 = n0 * n_groups
    var w_row1 = (n0 + 1) * k_int
    var s_row1 = (n0 + 1) * n_groups

    var acc0 = Float32(0.0)
    var acc1 = Float32(0.0)

    if k_int < 512:
        # Full 32-lane utilization for K=256 (hc_up runs 80x/token!)
        var k = lane * 8
        while k < k_int:
            var xv = x_ptr.unsafe_load[width=8, alignment=16](k).cast[DType.float32]()
            var g_idx = k >> 5
            var w0 = w_ptr.unsafe_load[width=8, alignment=8](w_row0 + k).cast[DType.float32]()
            var sc0 = Float32(s_ptr[unsafe_offset=s_row0 + g_idx])
            acc0 += (w0 * xv).reduce_add() * sc0
            if has_n1:
                var w1 = w_ptr.unsafe_load[width=8, alignment=8](w_row1 + k).cast[DType.float32]()
                var sc1 = Float32(s_ptr[unsafe_offset=s_row1 + g_idx])
                acc1 += (w1 * xv).reduce_add() * sc1
            k += WARP * 8
    else:
        var k = lane * 16
        while k < k_int:
            var xv = x_ptr.unsafe_load[width=16, alignment=16](k).cast[DType.float32]()
            var g_idx = k >> 5
            var w0 = w_ptr.unsafe_load[width=16, alignment=16](w_row0 + k).cast[DType.float32]()
            var sc0 = Float32(s_ptr[unsafe_offset=s_row0 + g_idx])
            acc0 += (w0 * xv).reduce_add() * sc0
            if has_n1:
                var w1 = w_ptr.unsafe_load[width=16, alignment=16](w_row1 + k).cast[DType.float32]()
                var sc1 = Float32(s_ptr[unsafe_offset=s_row1 + g_idx])
                acc1 += (w1 * xv).reduce_add() * sc1
            k += WARP * 16

    var r0 = warp.sum(acc0)
    if lane == 0:
        out_ptr[unsafe_offset=n0] = BFloat16(r0)
    if has_n1:
        var r1 = warp.sum(acc1)
        if lane == 0:
            out_ptr[unsafe_offset=n0 + 1] = BFloat16(r1)


def _linear_w8a16_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[Int8, MutAnyOrigin],
    s_ptr: Pointer[BFloat16, MutAnyOrigin],
    M: Int32,
    N: Int32,
    K: Int32,
):
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * WARPS_PER_BLOCK + warp_id
    var n_int = Int(N)
    if n >= n_int:
        return

    var m_int = Int(M)
    var t_start = Int(block_idx.y) * TILE_M
    if t_start >= m_int:
        return
    var t_end = t_start + TILE_M
    if t_end > m_int:
        t_end = m_int

    var k_int = Int(K)
    var n_groups = k_int >> 5
    var w_row = n * k_int
    var s_row = n * n_groups

    if t_end - t_start == 4:
        var acc0 = Float32(0.0)
        var acc1 = Float32(0.0)
        var acc2 = Float32(0.0)
        var acc3 = Float32(0.0)
        var x0_base = t_start * k_int
        var x1_base = (t_start + 1) * k_int
        var x2_base = (t_start + 2) * k_int
        var x3_base = (t_start + 3) * k_int

        var k = lane * 16
        while k < k_int:
            var w_vec = w_ptr.unsafe_load[width=16, alignment=16](w_row + k).cast[DType.float32]()
            var sc = Float32(s_ptr[unsafe_offset=s_row + (k >> 5)])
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
            out_ptr[unsafe_offset=t_start * n_int + n] = BFloat16(r0)
            out_ptr[unsafe_offset=(t_start + 1) * n_int + n] = BFloat16(r1)
            out_ptr[unsafe_offset=(t_start + 2) * n_int + n] = BFloat16(r2)
            out_ptr[unsafe_offset=(t_start + 3) * n_int + n] = BFloat16(r3)
    else:
        var t = t_start
        while t < t_end:
            var acc = Float32(0.0)
            var x_base = t * k_int
            var k = lane * 16
            while k < k_int:
                var w_vec = w_ptr.unsafe_load[width=16, alignment=16](w_row + k).cast[DType.float32]()
                var sc = Float32(s_ptr[unsafe_offset=s_row + (k >> 5)])
                var xv = x_ptr.unsafe_load[width=16, alignment=16](x_base + k).cast[DType.float32]()
                acc += (w_vec * xv).reduce_add() * sc
                k += WARP * 16
            var res = warp.sum(acc)
            if lane == 0:
                out_ptr[unsafe_offset=t * n_int + n] = BFloat16(res)
            t += 1


def _linear_w4a16_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
    s_ptr: Pointer[BFloat16, MutAnyOrigin],
    M: Int32,
    N: Int32,
    K: Int32,
):
    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * WARPS_PER_BLOCK + warp_id
    var n_int = Int(N)
    if n >= n_int:
        return

    var m_int = Int(M)
    var t_start = Int(block_idx.y) * TILE_M
    if t_start >= m_int:
        return
    var t_end = t_start + TILE_M
    if t_end > m_int:
        t_end = m_int

    var k_int = Int(K)
    var k_half = k_int >> 1
    var n_groups = k_int >> 5
    var w_row = n * k_half
    var s_row = n * n_groups

    if t_end - t_start == 4:
        var acc0 = Float32(0.0)
        var acc1 = Float32(0.0)
        var acc2 = Float32(0.0)
        var acc3 = Float32(0.0)
        var x0_base = t_start * k_int
        var x1_base = (t_start + 1) * k_int
        var x2_base = (t_start + 2) * k_int
        var x3_base = (t_start + 3) * k_int

        var k = lane * 16
        while k < k_int:
            var packed = w_ptr.unsafe_load[width=8, alignment=8](w_row + (k >> 1))
            var lo = (packed & 0x0F).cast[DType.float32]() - Float32(8.0)
            var hi = ((packed >> 4) & 0x0F).cast[DType.float32]() - Float32(8.0)
            var sc = Float32(s_ptr[unsafe_offset=s_row + (k >> 5)])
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
            out_ptr[unsafe_offset=t_start * n_int + n] = BFloat16(r0)
            out_ptr[unsafe_offset=(t_start + 1) * n_int + n] = BFloat16(r1)
            out_ptr[unsafe_offset=(t_start + 2) * n_int + n] = BFloat16(r2)
            out_ptr[unsafe_offset=(t_start + 3) * n_int + n] = BFloat16(r3)
    else:
        var t = t_start
        while t < t_end:
            var acc = Float32(0.0)
            var x_base = t * k_int
            var k = lane * 16
            while k < k_int:
                var packed = w_ptr.unsafe_load[width=8, alignment=8](w_row + (k >> 1))
                var lo = (packed & 0x0F).cast[DType.float32]() - Float32(8.0)
                var hi = ((packed >> 4) & 0x0F).cast[DType.float32]() - Float32(8.0)
                var sc = Float32(s_ptr[unsafe_offset=s_row + (k >> 5)])
                var x_lo = x_ptr.unsafe_load[width=8, alignment=16](x_base + k).cast[DType.float32]()
                var x_hi = x_ptr.unsafe_load[width=8, alignment=16](x_base + k + 8).cast[DType.float32]()
                acc += (lo * x_lo + hi * x_hi).reduce_add() * sc
                k += WARP * 16
            var res = warp.sum(acc)
            if lane == 0:
                out_ptr[unsafe_offset=t * n_int + n] = BFloat16(res)
            t += 1


def _dequant_int8_bf16_t_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[Int8, MutAnyOrigin],
    s_ptr: Pointer[BFloat16, MutAnyOrigin],
    N: Int32,
    K: Int32,
):
    """Vectorized 64x64 tiled W8A16 dequant + transpose: W_i8[N, K] -> W_bf16_T[K, N].
    64B coalesced int8 loads + bank-conflict-free 64x65 LDS + 128B coalesced BF16 stores!
    """
    var tile = stack_allocation[64 * 65, BFloat16, address_space=AddressSpace.shared]()
    var tx = Int(thread_idx.x)   # 0..15
    var ty = Int(thread_idx.y)   # 0..15
    var bk = Int(block_idx.x) * 64
    var bn = Int(block_idx.y) * 64
    var n_int = Int(N)
    var k_int = Int(K)
    var n_groups = k_int >> 5

    var k_loc = tx * 4
    var k_g = bk + k_loc
    var g_col = k_g >> 5

    # Read phase: 16x16 threads x 4 rows x 4 int8 = 64x64 tile (64B coalesced int8 loads)
    comptime for r in range(4):
        var n_loc = ty + r * 16
        var n_g = bn + n_loc
        if n_g < n_int and k_g + 3 < k_int:
            var w4 = w_ptr.unsafe_load[width=4, alignment=4](n_g * k_int + k_g).cast[DType.float32]()
            var sc = Float32(s_ptr[unsafe_offset=n_g * n_groups + g_col])
            var v4 = (w4 * sc).cast[DType.bfloat16]()
            var t_off = n_loc * 65 + k_loc
            tile[unsafe_offset=t_off] = v4[0]
            tile[unsafe_offset=t_off + 1] = v4[1]
            tile[unsafe_offset=t_off + 2] = v4[2]
            tile[unsafe_offset=t_off + 3] = v4[3]
        elif n_g < n_int and k_g < k_int:
            var sc = Float32(s_ptr[unsafe_offset=n_g * n_groups + g_col])
            var t_off = n_loc * 65 + k_loc
            for j in range(4):
                if k_g + j < k_int:
                    tile[unsafe_offset=t_off + j] = BFloat16(Float32(w_ptr[unsafe_offset=n_g * k_int + k_g + j]) * sc)
    barrier()

    # Write phase: 16x16 threads x 4 K-rows x 4 BF16 = 128B coalesced BF16 stores!
    var n_loc_w = tx * 4
    var n_g_w = bn + n_loc_w
    comptime for r in range(4):
        var k_loc_w = ty + r * 16
        var k_g_w = bk + k_loc_w
        if k_g_w < k_int:
            var out4 = SIMD[DType.bfloat16, 4](
                tile[unsafe_offset=(n_loc_w) * 65 + k_loc_w],
                tile[unsafe_offset=(n_loc_w + 1) * 65 + k_loc_w],
                tile[unsafe_offset=(n_loc_w + 2) * 65 + k_loc_w],
                tile[unsafe_offset=(n_loc_w + 3) * 65 + k_loc_w],
            )
            if n_g_w + 3 < n_int:
                out_ptr.unsafe_store[alignment=8](k_g_w * n_int + n_g_w, out4)
            else:
                for j in range(4):
                    if n_g_w + j < n_int:
                        out_ptr[unsafe_offset=k_g_w * n_int + n_g_w + j] = out4[j]


def _dequant_int4_bf16_t_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
    s_ptr: Pointer[BFloat16, MutAnyOrigin],
    N: Int32,
    K: Int32,
):
    """Fused INT4 dequant + tiled shared-memory transpose: W_u4[N, K//2] -> W_bf16_T[K, N]."""
    var tile = stack_allocation[16 * 17, BFloat16, address_space=AddressSpace.shared]()
    var tx = Int(thread_idx.x)
    var ty = Int(thread_idx.y)
    var k_in = Int(block_idx.x) * 16 + tx
    var n_in = Int(block_idx.y) * 16 + ty
    var n_int = Int(N)
    var k_int = Int(K)
    var k_half = k_int >> 1
    var n_groups = k_int >> 5

    if n_in < n_int and k_in < k_int:
        var byte_col = Int(block_idx.x) * 8 + (tx & 7)
        var packed = w_ptr[unsafe_offset=n_in * k_half + byte_col]
        var nib = (packed & 0x0F) if tx < 8 else ((packed >> 4) & 0x0F)
        var wv = Float32(nib) - Float32(8.0)
        var sc = Float32(s_ptr[unsafe_offset=n_in * n_groups + (k_in >> 5)])
        tile[unsafe_offset=ty * 17 + tx] = BFloat16(wv * sc)
    barrier()

    var n_out = Int(block_idx.y) * 16 + tx
    var k_out = Int(block_idx.x) * 16 + ty
    if k_out < k_int and n_out < n_int:
        out_ptr[unsafe_offset=k_out * n_int + n_out] = tile[unsafe_offset=tx * 17 + ty]


@register("linear_int8_w8a16")
struct LinearInt8W8A16:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        X: Input & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
    ](
        output: Z,
        x: X,
        weight: W,
        scales: S,
        ctx: DeviceContext,
    ) raises where (
        Z.dtype == DType.bfloat16
        and X.dtype == DType.bfloat16
        and W.dtype == DType.int8
        and S.dtype == DType.bfloat16
    ):
        var out_tt = output.to_tile_tensor()
        var x_tt = x.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var s_tt = scales.to_tile_tensor()

        var M = Int(x_tt.dim[0]())
        var K = Int(x_tt.dim[1]())
        var N = Int(w_tt.dim[0]())

        # Optimal M=1 dispatch:
        #   - K < 512: width=8 full-warp path
        #   - N <= 1024 and K >= 2048: 4-warps-per-row Split-K (saturates all 40 CUs!)
        #   - Otherwise M == 1: dedicated ultra-low-VGPR 1-row/warp kernel (no 4-row prefill branch!)
        if M == 1:
            if K < 512:
                var grid_x = ((N + 1) // 2 + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK
                ctx.enqueue_function[_linear_w8a16_decode_2row_kernel](
                    out_tt.unsafe_ptr(),
                    x_tt.unsafe_ptr(),
                    w_tt.unsafe_ptr(),
                    s_tt.unsafe_ptr(),
                    Int32(N),
                    Int32(K),
                    grid_dim=(grid_x, 1, 1),
                    block_dim=(BLOCK_THREADS, 1, 1),
                )
            elif N <= 512 and K >= 4096:
                ctx.enqueue_function[_linear_w8a16_m1_splitk_kernel](
                    out_tt.unsafe_ptr(),
                    x_tt.unsafe_ptr(),
                    w_tt.unsafe_ptr(),
                    s_tt.unsafe_ptr(),
                    Int32(N),
                    Int32(K),
                    grid_dim=(N, 1, 1),
                    block_dim=(BLOCK_THREADS, 1, 1),
                )
            else:
                var grid_x = (N + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK
                ctx.enqueue_function[_linear_w8a16_m1_kernel](
                    out_tt.unsafe_ptr(),
                    x_tt.unsafe_ptr(),
                    w_tt.unsafe_ptr(),
                    s_tt.unsafe_ptr(),
                    Int32(N),
                    Int32(K),
                    grid_dim=(grid_x, 1, 1),
                    block_dim=(BLOCK_THREADS, 1, 1),
                )
            return

        if M == 3 and K >= 512:
            var grid_x = (N + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK
            ctx.enqueue_function[_linear_w8a16_m3_kernel](
                out_tt.unsafe_ptr(),
                x_tt.unsafe_ptr(),
                w_tt.unsafe_ptr(),
                s_tt.unsafe_ptr(),
                Int32(N),
                Int32(K),
                grid_dim=(grid_x, 1, 1),
                block_dim=(BLOCK_THREADS, 1, 1),
            )
            return

        var grid_x = (N + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK
        var grid_y = (M + TILE_M - 1) // TILE_M
        ctx.enqueue_function[_linear_w8a16_kernel](
            out_tt.unsafe_ptr(),
            x_tt.unsafe_ptr(),
            w_tt.unsafe_ptr(),
            s_tt.unsafe_ptr(),
            Int32(M),
            Int32(N),
            Int32(K),
            grid_dim=(grid_x, grid_y, 1),
            block_dim=(BLOCK_THREADS, 1, 1),
        )


@register("linear_int4_w4a16")
struct LinearInt4W4A16:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        X: Input & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
    ](
        output: Z,
        x: X,
        weight: W,
        scales: S,
        ctx: DeviceContext,
    ) raises where (
        Z.dtype == DType.bfloat16
        and X.dtype == DType.bfloat16
        and W.dtype == DType.uint8
        and S.dtype == DType.bfloat16
    ):
        var out_tt = output.to_tile_tensor()
        var x_tt = x.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var s_tt = scales.to_tile_tensor()

        var M = Int(x_tt.dim[0]())
        var K = Int(x_tt.dim[1]())
        var N = Int(w_tt.dim[0]())

        var grid_x = (N + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK
        var grid_y = (M + TILE_M - 1) // TILE_M
        ctx.enqueue_function[_linear_w4a16_kernel](
            out_tt.unsafe_ptr(),
            x_tt.unsafe_ptr(),
            w_tt.unsafe_ptr(),
            s_tt.unsafe_ptr(),
            Int32(M),
            Int32(N),
            Int32(K),
            grid_dim=(grid_x, grid_y, 1),
            block_dim=(BLOCK_THREADS, 1, 1),
        )


@register("dequant_int8_bf16")
struct DequantInt8BF16:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
    ](
        output: Z,
        weight: W,
        scales: S,
        ctx: DeviceContext,
    ) raises where (
        Z.dtype == DType.bfloat16
        and W.dtype == DType.int8
        and S.dtype == DType.bfloat16
    ):
        var out_tt = output.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var s_tt = scales.to_tile_tensor()
        var N = Int(w_tt.dim[0]())
        var K = Int(w_tt.dim[1]())
        ctx.enqueue_function[_dequant_int8_bf16_t_kernel](
            out_tt.unsafe_ptr(),
            w_tt.unsafe_ptr(),
            s_tt.unsafe_ptr(),
            Int32(N),
            Int32(K),
            grid_dim=((K + 63) // 64, (N + 63) // 64, 1),
            block_dim=(16, 16, 1),
        )


@register("dequant_int4_bf16")
struct DequantInt4BF16:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
    ](
        output: Z,
        weight: W,
        scales: S,
        ctx: DeviceContext,
    ) raises where (
        Z.dtype == DType.bfloat16
        and W.dtype == DType.uint8
        and S.dtype == DType.bfloat16
    ):
        var out_tt = output.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var s_tt = scales.to_tile_tensor()
        var K = Int(out_tt.dim[0]())
        var N = Int(out_tt.dim[1]())
        ctx.enqueue_function[_dequant_int4_bf16_t_kernel](
            out_tt.unsafe_ptr(),
            w_tt.unsafe_ptr(),
            s_tt.unsafe_ptr(),
            Int32(N),
            Int32(K),
            grid_dim=((K + 15) // 16, (N + 15) // 16, 1),
            block_dim=(16, 16, 1),
        )
