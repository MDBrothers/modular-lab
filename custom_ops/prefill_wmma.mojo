"""Stage 6 High-Throughput Batched Prefill Mojo 1.4 Kernels (M = 128 / 256).

Includes:
  - `dequant_q5_k_bf16`: 64x32 warp-broadcast Q5_K dequant + 128B-coalesced transpose -> [K, N] BF16
  - `dequant_q6_k_bf16`: 64x32 warp-broadcast Q6_K dequant + 128B-coalesced transpose -> [K, N] BF16
  - `qwen4_moe_group_tokens`: 1-block deterministic counting sort + 8-token work-tile decomposition (512 tiles)
  - `grouped_matmul_iq4_xs_swiglu_sorted`: work-tiled 8-token IQ4_XS MoE (0 stragglers, low VGPR!)
  - `grouped_matmul_q4_k_sorted`: work-tiled 8-token Q4_K MoE (0 stragglers, 1x weight read/tile!)
  - `qwen4_gdn_prefill_chunk`: single-launch L2-hot GDN prefill for M=128/256 (2 launches total!)
"""

from extensibility import Input, MutableInput, Output, Tensor, TileTensorable, register
from max.gpu import barrier, block_idx, lane_id, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from std.math import exp, log, rsqrt
from std.memory import Pointer, bitcast, stack_allocation


comptime WARP = 32
comptime WARPS_PER_BLOCK = 4
comptime BLOCK_THREADS = WARP * WARPS_PER_BLOCK
comptime IQ4_XS_BLOCK_BYTES = 136
comptime Q4_K_BLOCK_BYTES = 144
comptime Q5_K_BLOCK_BYTES = 176
comptime Q6_K_BLOCK_BYTES = 210
comptime MAX_MOE_TILES = 512

comptime D_HEAD = 128
comptime H_K = 16
comptime H_V = 32
comptime CONV_C = 8192
comptime Z_DIM = 4096
comptime INV_SQRT_D = Float32(0.08838834764831845)
comptime EPS = Float32(1e-6)

comptime LUT_W0 = UInt32(0xBFAD9881)
comptime LUT_W1 = UInt32(0xF6EADDCF)
comptime LUT_W2 = UInt32(0x26190D01)
comptime LUT_W3 = UInt32(0x71594535)


@always_inline
def _f16_from_u16(bits: UInt16) -> Float32:
    return bitcast[DType.float16](bits).cast[DType.float32]()


@always_inline
def _iq4nl_lookup(nib: UInt8) -> Float32:
    var w01 = LUT_W0 if (nib & 4) == 0 else LUT_W1
    var w23 = LUT_W2 if (nib & 4) == 0 else LUT_W3
    var w = w01 if (nib & 8) == 0 else w23
    var b = UInt8((w >> UInt32((nib & 3) * 8)) & 0xFF)
    return Float32(bitcast[DType.int8](b))


def _dequant_q5_k_bf16_t_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
    N: Int32,
    K: Int32,
):
    """64x64 paired-nibble Q5_K dequant + 128B-coalesced transpose: W_q5k[N, K_bytes] -> W_bf16_T[K, N].
    Reads h4, qh, and qs ONCE per pair of 32-elem sub-blocks (low + high nibbles),
    halving DRAM reads vs 64x32 and writing 128B-coalesced BF16x2 stores!
    """
    var tile = stack_allocation[64 * 65, BFloat16, address_space=AddressSpace.shared]()
    var tx = Int(thread_idx.x)   # 0..31 (elem inside 32-elem sub-block)
    var wy = Int(thread_idx.y)   # 0..3 (4 warps)
    var k_pair = Int(block_idx.x)
    var bn = Int(block_idx.y) * 64
    var bk = k_pair * 64
    var n_int = Int(N)
    var k_int = Int(K)
    var n_blocks = k_int >> 8

    var b = k_pair >> 2          # 256-elem super-block
    var pair = k_pair & 3        # 0..3 -> sub0 = 2*pair, sub1 = 2*pair + 1
    var sub0 = pair * 2
    var sub1 = sub0 + 1
    var sub_lo = pair < 2
    var sh8_0 = UInt32((sub0 & 3) * 8)
    var sh8_1 = UInt32((sub1 & 3) * 8)
    var qs_off = 48 + pair * 32 + tx
    var qh_off = 16 + tx
    var qh_sh0 = UInt8(sub0)
    var qh_sh1 = UInt8(sub1)

    comptime for r in range(16):
        var n_loc = wy * 16 + r
        var n_g = bn + n_loc
        if n_g < n_int:
            var blk_off = (n_g * n_blocks + b) * Q5_K_BLOCK_BYTES
            var dl0 = Float32(0.0); var ml0 = Float32(0.0)
            var dl1 = Float32(0.0); var ml1 = Float32(0.0)
            if tx == 0:
                var h4 = bitcast[DType.uint32, 4](w_ptr.unsafe_load[width=16, alignment=16](blk_off))
                var d = _f16_from_u16(UInt16(h4[0] & 0xFFFF))
                var dmin = _f16_from_u16(UInt16(h4[0] >> 16))

                var b_d0 = (h4[1] >> sh8_0) & 0xFF
                var b_m0 = (h4[2] >> sh8_0) & 0xFF
                var b_md0 = (h4[3] >> sh8_0) & 0xFF
                var sc0 = (b_d0 & 0x3F) if sub_lo else ((b_md0 & 0x0F) | ((b_d0 >> 2) & 0x30))
                var m0 = (b_m0 & 0x3F) if sub_lo else ((b_md0 >> 4) | ((b_m0 >> 2) & 0x30))
                dl0 = d * Float32(sc0); ml0 = dmin * Float32(m0)

                var b_d1 = (h4[1] >> sh8_1) & 0xFF
                var b_m1 = (h4[2] >> sh8_1) & 0xFF
                var b_md1 = (h4[3] >> sh8_1) & 0xFF
                var sc1 = (b_d1 & 0x3F) if sub_lo else ((b_md1 & 0x0F) | ((b_d1 >> 2) & 0x30))
                var m1 = (b_m1 & 0x3F) if sub_lo else ((b_md1 >> 4) | ((b_m1 >> 2) & 0x30))
                dl1 = d * Float32(sc1); ml1 = dmin * Float32(m1)

            dl0 = warp.broadcast(dl0); ml0 = warp.broadcast(ml0)
            dl1 = warp.broadcast(dl1); ml1 = warp.broadcast(ml1)

            var qs_byte = w_ptr[unsafe_offset=blk_off + qs_off]
            var qh_byte = w_ptr[unsafe_offset=blk_off + qh_off]
            var q0 = (qs_byte & 0x0F) | (((qh_byte >> qh_sh0) & 0x01) << 4)
            var q1 = ((qs_byte >> 4) & 0x0F) | (((qh_byte >> qh_sh1) & 0x01) << 4)
            tile[unsafe_offset=n_loc * 65 + tx] = BFloat16(Float32(q0) * dl0 - ml0)
            tile[unsafe_offset=n_loc * 65 + 32 + tx] = BFloat16(Float32(q1) * dl1 - ml1)
    barrier()

    # Write phase: 4 warps x 16 K-rows x (32 lanes x 2 BF16 = 128B coalesced store!)
    var n_loc_w = tx * 2
    var n_g_w = bn + n_loc_w
    comptime for r in range(16):
        var k_loc_w = wy * 16 + r
        var k_g_w = bk + k_loc_w
        if k_g_w < k_int:
            if n_g_w + 1 < n_int:
                var out2 = SIMD[DType.bfloat16, 2](
                    tile[unsafe_offset=n_loc_w * 65 + k_loc_w],
                    tile[unsafe_offset=(n_loc_w + 1) * 65 + k_loc_w],
                )
                out_ptr.unsafe_store[alignment=4](k_g_w * n_int + n_g_w, out2)
            elif n_g_w < n_int:
                out_ptr[unsafe_offset=k_g_w * n_int + n_g_w] = tile[unsafe_offset=n_loc_w * 65 + k_loc_w]


def _dequant_q6_k_bf16_t_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
    N: Int32,
    K: Int32,
    ROW_BYTES: Int32,
):
    """64x32 tiled Q6_K dequant + 128B-coalesced transpose: W_q6k[N, ROW_BYTES] -> W_bf16_T[K, N]."""
    var tile = stack_allocation[64 * 33, BFloat16, address_space=AddressSpace.shared]()
    var tx = Int(thread_idx.x)   # 0..31
    var wy = Int(thread_idx.y)   # 0..3
    var k_blk = Int(block_idx.x)
    var bn = Int(block_idx.y) * 64
    var bk = k_blk * 32
    var n_int = Int(N)
    var k_int = Int(K)
    var row_b = Int(ROW_BYTES)

    var b = k_blk >> 3
    var sub = k_blk & 7
    var half = sub >> 2
    var q_sub = sub & 3
    var sc_off = 192 + sub * 2 + (tx >> 4)
    var ql_off = half * 64 + (q_sub & 1) * 32 + tx
    var qh_off = 128 + half * 32 + tx
    var ql_shift = UInt8((q_sub >> 1) * 4)
    var qh_shift = UInt8(q_sub * 2)

    comptime for r in range(16):
        var n_loc = wy * 16 + r
        var n_g = bn + n_loc
        if n_g < n_int:
            var blk_off = n_g * row_b + b * Q6_K_BLOCK_BYTES
            var d = Float32(0.0)
            if tx == 0:
                d = _f16_from_u16(
                    UInt16(w_ptr[unsafe_offset=blk_off + 208])
                    | (UInt16(w_ptr[unsafe_offset=blk_off + 209]) << 8)
                )
            d = warp.broadcast(d)
            var sc_i8 = bitcast[DType.int8](w_ptr[unsafe_offset=blk_off + sc_off])
            var ql_b = w_ptr[unsafe_offset=blk_off + ql_off]
            var qh_b = w_ptr[unsafe_offset=blk_off + qh_off]
            var q = ((ql_b >> ql_shift) & 0x0F) | (((qh_b >> qh_shift) & 0x03) << 4)
            tile[unsafe_offset=n_loc * 33 + tx] = BFloat16((Float32(q) - Float32(32.0)) * (d * Float32(sc_i8)))
    barrier()

    var n_loc_w = tx * 2
    var n_g_w = bn + n_loc_w
    comptime for r in range(8):
        var k_loc_w = wy * 8 + r
        var k_g_w = bk + k_loc_w
        if k_g_w < k_int:
            if n_g_w + 1 < n_int:
                var out2 = SIMD[DType.bfloat16, 2](
                    tile[unsafe_offset=n_loc_w * 33 + k_loc_w],
                    tile[unsafe_offset=(n_loc_w + 1) * 33 + k_loc_w],
                )
                out_ptr.unsafe_store[alignment=4](k_g_w * n_int + n_g_w, out2)
            elif n_g_w < n_int:
                out_ptr[unsafe_offset=k_g_w * n_int + n_g_w] = tile[unsafe_offset=n_loc_w * 33 + k_loc_w]


def _moe_group_tokens_256_kernel(
    tile_meta_ptr: Pointer[UInt32, MutAnyOrigin],
    sorted_ptr: Pointer[Int32, MutAnyOrigin],
    ids_ptr: Pointer[Int32, MutAnyOrigin],
    N_SLOTS: Int32,
):
    """1-block (256 threads) deterministic counting sort + 8-token work-tile decomposition!
    Emits:
      - sorted_ptr[0..N_SLOTS-1]: slot indices grouped by expert ID
      - tile_meta_ptr[0..511]: packed (expert_id << 20) | (p_start << 4) | count (count in 1..8; 0=empty)
    Eliminates straggler tail latency when popular experts get 20-50 tokens!
    """
    var e = Int(thread_idx.x)   # 0..255
    var n_slots = Int(N_SLOTS)
    var ids_smem = stack_allocation[2048, Int32, address_space=AddressSpace.shared]()
    var cnt_smem = stack_allocation[256, Int32, address_space=AddressSpace.shared]()
    var off_smem = stack_allocation[257, Int32, address_space=AddressSpace.shared]()
    var toff_smem = stack_allocation[257, Int32, address_space=AddressSpace.shared]()

    var s = e
    while s < n_slots:
        ids_smem[unsafe_offset=s] = ids_ptr[unsafe_offset=s]
        s += 256
    barrier()

    var cnt = Int32(0)
    var i = 0
    while i < n_slots:
        if ids_smem[unsafe_offset=i] == Int32(e):
            cnt += 1
        i += 1
    cnt_smem[unsafe_offset=e] = cnt
    barrier()

    if e == 0:
        var r_slot = Int32(0)
        var r_tile = Int32(0)
        for j in range(256):
            var c_j = cnt_smem[unsafe_offset=j]
            off_smem[unsafe_offset=j] = r_slot
            toff_smem[unsafe_offset=j] = r_tile
            r_slot += c_j
            r_tile += (c_j + 7) >> 3
        off_smem[unsafe_offset=256] = r_slot
        toff_smem[unsafe_offset=256] = r_tile
    barrier()

    var base = Int(off_smem[unsafe_offset=e])
    var t_base = Int(toff_smem[unsafe_offset=e])
    var cnt_int = Int(cnt)

    # Scatter matching slot indices into sorted_slots[base .. base + cnt - 1]
    if cnt_int > 0:
        var wp = base
        i = 0
        while i < n_slots:
            if ids_smem[unsafe_offset=i] == Int32(e):
                sorted_ptr[unsafe_offset=wp] = Int32(i)
                wp += 1
            i += 1

        # Emit ceil(cnt / 8) parallel work tiles for expert e
        var k = 0
        var rem = cnt_int
        var p_cur = base
        while rem > 0:
            var take = 8 if rem >= 8 else rem
            tile_meta_ptr[unsafe_offset=t_base + k] = (
                (UInt32(e) << 20) | (UInt32(p_cur) << 4) | UInt32(take)
            )
            p_cur += take
            rem -= take
            k += 1

    # Zero-fill unused trailing work tiles [total_tiles .. MAX_MOE_TILES - 1]
    var total_tiles = Int(toff_smem[unsafe_offset=256])
    var tz = total_tiles + e
    while tz < MAX_MOE_TILES:
        tile_meta_ptr[unsafe_offset=tz] = UInt32(0)
        tz += 256


@always_inline
def _iq4xs_decode_vec8(
    blk_ptr: Pointer[UInt8, MutAnyOrigin],
    blk_off: Int,
    sub: Int,
    in_sub: Int,
    lut: Pointer[Float32, MutAnyOrigin, address_space=AddressSpace.shared],
) -> SIMD[DType.float32, 8]:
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
    var out = SIMD[DType.float32, 8](0.0)
    comptime for i in range(8):
        out[i] = lut[unsafe_offset=Int(nibs[i])] * dl
    return out


def _moe_iq4_xs_swiglu_sorted_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    wg_ptr: Pointer[UInt8, MutAnyOrigin],
    wu_ptr: Pointer[UInt8, MutAnyOrigin],
    tile_meta_ptr: Pointer[UInt32, MutAnyOrigin],
    sorted_ptr: Pointer[Int32, MutAnyOrigin],
    INTER: Int32,
    K: Int32,
):
    """Work-tiled 8-token IQ4_XS MoE gate+up+SwiGLU: reads each expert ONCE per 8 tokens!
    Decodes gate then up sequentially per K-block to stay under 64 VGPRs (100% occupancy!).
    """
    var meta = tile_meta_ptr[unsafe_offset=Int(block_idx.y)]
    var cnt = Int(meta & 0xF)
    if cnt == 0:
        return

    var lut = stack_allocation[16, Float32, address_space=AddressSpace.shared]()
    if Int(thread_idx.x) < 16:
        lut[unsafe_offset=Int(thread_idx.x)] = _iq4nl_lookup(UInt8(thread_idx.x))
    barrier()

    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * WARPS_PER_BLOCK + warp_id
    var inter_int = Int(INTER)
    if n >= inter_int:
        return

    var e = Int(meta >> 20)
    var p0 = Int((meta >> 4) & 0xFFFF)
    var k_int = Int(K)
    var n_blocks = k_int >> 8
    var row_bytes = n_blocks * IQ4_XS_BLOCK_BYTES
    var row_off = (e * inter_int + n) * row_bytes

    var sub = lane >> 2
    var in_sub = lane & 3
    var k_lane = lane * 8
    var b_mask = n_blocks - 1

    # Load up to 8 slot indices (clamped to p0 when i >= cnt)
    var s0 = Int(sorted_ptr[unsafe_offset=p0])
    var s1 = Int(sorted_ptr[unsafe_offset=p0 + 1]) if cnt > 1 else s0
    var s2 = Int(sorted_ptr[unsafe_offset=p0 + 2]) if cnt > 2 else s0
    var s3 = Int(sorted_ptr[unsafe_offset=p0 + 3]) if cnt > 3 else s0
    var s4 = Int(sorted_ptr[unsafe_offset=p0 + 4]) if cnt > 4 else s0
    var s5 = Int(sorted_ptr[unsafe_offset=p0 + 5]) if cnt > 5 else s0
    var s6 = Int(sorted_ptr[unsafe_offset=p0 + 6]) if cnt > 6 else s0
    var s7 = Int(sorted_ptr[unsafe_offset=p0 + 7]) if cnt > 7 else s0

    var xb0 = (s0 >> 3) * k_int
    var xb1 = (s1 >> 3) * k_int
    var xb2 = (s2 >> 3) * k_int
    var xb3 = (s3 >> 3) * k_int
    var xb4 = (s4 >> 3) * k_int
    var xb5 = (s5 >> 3) * k_int
    var xb6 = (s6 >> 3) * k_int
    var xb7 = (s7 >> 3) * k_int

    var ag = SIMD[DType.float32, 8](0.0)
    var au = SIMD[DType.float32, 8](0.0)

    # Branchless 8-token fast path (1-pass x loads, ZERO branches in K-loop!)
    if cnt == 8:
        var b = n & b_mask
        var it = 0
        while it < n_blocks:
            var blk_off = row_off + b * IQ4_XS_BLOCK_BYTES
            var ko = (b << 8) + k_lane
            var wg8 = _iq4xs_decode_vec8(wg_ptr, blk_off, sub, in_sub, lut)
            var wu8 = _iq4xs_decode_vec8(wu_ptr, blk_off, sub, in_sub, lut)

            var x0 = x_ptr.unsafe_load[width=8, alignment=16](xb0 + ko).cast[DType.float32]()
            ag[0] += (wg8 * x0).reduce_add(); au[0] += (wu8 * x0).reduce_add()
            var x1 = x_ptr.unsafe_load[width=8, alignment=16](xb1 + ko).cast[DType.float32]()
            ag[1] += (wg8 * x1).reduce_add(); au[1] += (wu8 * x1).reduce_add()
            var x2 = x_ptr.unsafe_load[width=8, alignment=16](xb2 + ko).cast[DType.float32]()
            ag[2] += (wg8 * x2).reduce_add(); au[2] += (wu8 * x2).reduce_add()
            var x3 = x_ptr.unsafe_load[width=8, alignment=16](xb3 + ko).cast[DType.float32]()
            ag[3] += (wg8 * x3).reduce_add(); au[3] += (wu8 * x3).reduce_add()
            var x4 = x_ptr.unsafe_load[width=8, alignment=16](xb4 + ko).cast[DType.float32]()
            ag[4] += (wg8 * x4).reduce_add(); au[4] += (wu8 * x4).reduce_add()
            var x5 = x_ptr.unsafe_load[width=8, alignment=16](xb5 + ko).cast[DType.float32]()
            ag[5] += (wg8 * x5).reduce_add(); au[5] += (wu8 * x5).reduce_add()
            var x6 = x_ptr.unsafe_load[width=8, alignment=16](xb6 + ko).cast[DType.float32]()
            ag[6] += (wg8 * x6).reduce_add(); au[6] += (wu8 * x6).reduce_add()
            var x7 = x_ptr.unsafe_load[width=8, alignment=16](xb7 + ko).cast[DType.float32]()
            ag[7] += (wg8 * x7).reduce_add(); au[7] += (wu8 * x7).reduce_add()

            b = (b + 1) & b_mask
            it += 1
    elif cnt <= 4:
        # Branchless 4-slot tail (clamped s1..s3 avoid branches in K-loop!)
        var b = n & b_mask
        var it = 0
        while it < n_blocks:
            var blk_off = row_off + b * IQ4_XS_BLOCK_BYTES
            var ko = (b << 8) + k_lane
            var wg8 = _iq4xs_decode_vec8(wg_ptr, blk_off, sub, in_sub, lut)
            var wu8 = _iq4xs_decode_vec8(wu_ptr, blk_off, sub, in_sub, lut)

            var x0 = x_ptr.unsafe_load[width=8, alignment=16](xb0 + ko).cast[DType.float32]()
            ag[0] += (wg8 * x0).reduce_add(); au[0] += (wu8 * x0).reduce_add()
            var x1 = x_ptr.unsafe_load[width=8, alignment=16](xb1 + ko).cast[DType.float32]()
            ag[1] += (wg8 * x1).reduce_add(); au[1] += (wu8 * x1).reduce_add()
            var x2 = x_ptr.unsafe_load[width=8, alignment=16](xb2 + ko).cast[DType.float32]()
            ag[2] += (wg8 * x2).reduce_add(); au[2] += (wu8 * x2).reduce_add()
            var x3 = x_ptr.unsafe_load[width=8, alignment=16](xb3 + ko).cast[DType.float32]()
            ag[3] += (wg8 * x3).reduce_add(); au[3] += (wu8 * x3).reduce_add()

            b = (b + 1) & b_mask
            it += 1
    else:
        # cnt in 5..7: branchless 8-slot load (clamped s5..s7 hit L1 cache for free!)
        var b = n & b_mask
        var it = 0
        while it < n_blocks:
            var blk_off = row_off + b * IQ4_XS_BLOCK_BYTES
            var ko = (b << 8) + k_lane
            var wg8 = _iq4xs_decode_vec8(wg_ptr, blk_off, sub, in_sub, lut)
            var wu8 = _iq4xs_decode_vec8(wu_ptr, blk_off, sub, in_sub, lut)

            var x0 = x_ptr.unsafe_load[width=8, alignment=16](xb0 + ko).cast[DType.float32]()
            ag[0] += (wg8 * x0).reduce_add(); au[0] += (wu8 * x0).reduce_add()
            var x1 = x_ptr.unsafe_load[width=8, alignment=16](xb1 + ko).cast[DType.float32]()
            ag[1] += (wg8 * x1).reduce_add(); au[1] += (wu8 * x1).reduce_add()
            var x2 = x_ptr.unsafe_load[width=8, alignment=16](xb2 + ko).cast[DType.float32]()
            ag[2] += (wg8 * x2).reduce_add(); au[2] += (wu8 * x2).reduce_add()
            var x3 = x_ptr.unsafe_load[width=8, alignment=16](xb3 + ko).cast[DType.float32]()
            ag[3] += (wg8 * x3).reduce_add(); au[3] += (wu8 * x3).reduce_add()
            var x4 = x_ptr.unsafe_load[width=8, alignment=16](xb4 + ko).cast[DType.float32]()
            ag[4] += (wg8 * x4).reduce_add(); au[4] += (wu8 * x4).reduce_add()
            var x5 = x_ptr.unsafe_load[width=8, alignment=16](xb5 + ko).cast[DType.float32]()
            ag[5] += (wg8 * x5).reduce_add(); au[5] += (wu8 * x5).reduce_add()
            var x6 = x_ptr.unsafe_load[width=8, alignment=16](xb6 + ko).cast[DType.float32]()
            ag[6] += (wg8 * x6).reduce_add(); au[6] += (wu8 * x6).reduce_add()

            b = (b + 1) & b_mask
            it += 1

    # Reduce & scatter SwiGLU results back to original slot indices
    var rg0 = warp.sum(ag[0]); var ru0 = warp.sum(au[0])
    if lane == 0:
        out_ptr[unsafe_offset=s0 * inter_int + n] = BFloat16((rg0 / (Float32(1.0) + exp(-rg0))) * ru0)
    if cnt > 1:
        var rg1 = warp.sum(ag[1]); var ru1 = warp.sum(au[1])
        if lane == 0:
            out_ptr[unsafe_offset=s1 * inter_int + n] = BFloat16((rg1 / (Float32(1.0) + exp(-rg1))) * ru1)
    if cnt > 2:
        var rg2 = warp.sum(ag[2]); var ru2 = warp.sum(au[2])
        if lane == 0:
            out_ptr[unsafe_offset=s2 * inter_int + n] = BFloat16((rg2 / (Float32(1.0) + exp(-rg2))) * ru2)
    if cnt > 3:
        var rg3 = warp.sum(ag[3]); var ru3 = warp.sum(au[3])
        if lane == 0:
            out_ptr[unsafe_offset=s3 * inter_int + n] = BFloat16((rg3 / (Float32(1.0) + exp(-rg3))) * ru3)
    if cnt > 4:
        var rg4 = warp.sum(ag[4]); var ru4 = warp.sum(au[4])
        if lane == 0:
            out_ptr[unsafe_offset=s4 * inter_int + n] = BFloat16((rg4 / (Float32(1.0) + exp(-rg4))) * ru4)
    if cnt > 5:
        var rg5 = warp.sum(ag[5]); var ru5 = warp.sum(au[5])
        if lane == 0:
            out_ptr[unsafe_offset=s5 * inter_int + n] = BFloat16((rg5 / (Float32(1.0) + exp(-rg5))) * ru5)
    if cnt > 6:
        var rg6 = warp.sum(ag[6]); var ru6 = warp.sum(au[6])
        if lane == 0:
            out_ptr[unsafe_offset=s6 * inter_int + n] = BFloat16((rg6 / (Float32(1.0) + exp(-rg6))) * ru6)
    if cnt > 7:
        var rg7 = warp.sum(ag[7]); var ru7 = warp.sum(au[7])
        if lane == 0:
            out_ptr[unsafe_offset=s7 * inter_int + n] = BFloat16((rg7 / (Float32(1.0) + exp(-rg7))) * ru7)


def _moe_q4_k_sorted_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
    tile_meta_ptr: Pointer[UInt32, MutAnyOrigin],
    sorted_ptr: Pointer[Int32, MutAnyOrigin],
    N: Int32,
    K: Int32,
):
    """Work-tiled 8-token Q4_K MoE down projection: reads each expert ONCE per 8 tokens!"""
    var meta = tile_meta_ptr[unsafe_offset=Int(block_idx.y)]
    var cnt = Int(meta & 0xF)
    if cnt == 0:
        return

    var warp_id = Int(thread_idx.x) // WARP
    var lane = Int(lane_id())
    var n = Int(block_idx.x) * WARPS_PER_BLOCK + warp_id
    var n_int = Int(N)
    if n >= n_int:
        return

    var e = Int(meta >> 20)
    var p0 = Int((meta >> 4) & 0xFFFF)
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

    var s0 = Int(sorted_ptr[unsafe_offset=p0])
    var s1 = Int(sorted_ptr[unsafe_offset=p0 + 1]) if cnt > 1 else s0
    var s2 = Int(sorted_ptr[unsafe_offset=p0 + 2]) if cnt > 2 else s0
    var s3 = Int(sorted_ptr[unsafe_offset=p0 + 3]) if cnt > 3 else s0
    var s4 = Int(sorted_ptr[unsafe_offset=p0 + 4]) if cnt > 4 else s0
    var s5 = Int(sorted_ptr[unsafe_offset=p0 + 5]) if cnt > 5 else s0
    var s6 = Int(sorted_ptr[unsafe_offset=p0 + 6]) if cnt > 6 else s0
    var s7 = Int(sorted_ptr[unsafe_offset=p0 + 7]) if cnt > 7 else s0

    var xb0 = s0 * k_int
    var xb1 = s1 * k_int
    var xb2 = s2 * k_int
    var xb3 = s3 * k_int
    var xb4 = s4 * k_int
    var xb5 = s5 * k_int
    var xb6 = s6 * k_int
    var xb7 = s7 * k_int

    var acc = SIMD[DType.float32, 8](0.0)
    if cnt <= 4:
        var b = n & b_mask
        var it = 0
        while it < n_blocks:
            var blk_off = row_off + b * Q4_K_BLOCK_BYTES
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
            var w_f32 = ((q8 >> shift) & 0x0F).cast[DType.float32]() * dl - ml

            var ko = (b << 8) + k_lane
            acc[0] += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](xb0 + ko).cast[DType.float32]()).reduce_add()
            acc[1] += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](xb1 + ko).cast[DType.float32]()).reduce_add()
            acc[2] += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](xb2 + ko).cast[DType.float32]()).reduce_add()
            acc[3] += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](xb3 + ko).cast[DType.float32]()).reduce_add()
            b = (b + 1) & b_mask
            it += 1
    else:
        var b = n & b_mask
        var it = 0
        while it < n_blocks:
            var blk_off = row_off + b * Q4_K_BLOCK_BYTES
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
            var w_f32 = ((q8 >> shift) & 0x0F).cast[DType.float32]() * dl - ml

            var ko = (b << 8) + k_lane
            acc[0] += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](xb0 + ko).cast[DType.float32]()).reduce_add()
            acc[1] += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](xb1 + ko).cast[DType.float32]()).reduce_add()
            acc[2] += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](xb2 + ko).cast[DType.float32]()).reduce_add()
            acc[3] += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](xb3 + ko).cast[DType.float32]()).reduce_add()
            acc[4] += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](xb4 + ko).cast[DType.float32]()).reduce_add()
            acc[5] += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](xb5 + ko).cast[DType.float32]()).reduce_add()
            acc[6] += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](xb6 + ko).cast[DType.float32]()).reduce_add()
            acc[7] += (w_f32 * x_ptr.unsafe_load[width=8, alignment=16](xb7 + ko).cast[DType.float32]()).reduce_add()
            b = (b + 1) & b_mask
            it += 1

    var r0 = warp.sum(acc[0])
    if lane == 0:
        out_ptr[unsafe_offset=s0 * n_int + n] = BFloat16(r0)
    if cnt > 1:
        var r1 = warp.sum(acc[1])
        if lane == 0:
            out_ptr[unsafe_offset=s1 * n_int + n] = BFloat16(r1)
    if cnt > 2:
        var r2 = warp.sum(acc[2])
        if lane == 0:
            out_ptr[unsafe_offset=s2 * n_int + n] = BFloat16(r2)
    if cnt > 3:
        var r3 = warp.sum(acc[3])
        if lane == 0:
            out_ptr[unsafe_offset=s3 * n_int + n] = BFloat16(r3)
    if cnt > 4:
        var r4 = warp.sum(acc[4])
        if lane == 0:
            out_ptr[unsafe_offset=s4 * n_int + n] = BFloat16(r4)
    if cnt > 5:
        var r5 = warp.sum(acc[5])
        if lane == 0:
            out_ptr[unsafe_offset=s5 * n_int + n] = BFloat16(r5)
    if cnt > 6:
        var r6 = warp.sum(acc[6])
        if lane == 0:
            out_ptr[unsafe_offset=s6 * n_int + n] = BFloat16(r6)
    if cnt > 7:
        var r7 = warp.sum(acc[7])
        if lane == 0:
            out_ptr[unsafe_offset=s7 * n_int + n] = BFloat16(r7)


def _gdn_conv_chunk_kernel(
    conv_out_ptr: Pointer[Float32, MutAnyOrigin],
    conv_st_ptr: Pointer[Float32, MutAnyOrigin],
    qkvz_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_conv_ptr: Pointer[Float32, MutAnyOrigin],
    M: Int32,
):
    """Single-launch M-token causal conv1d + silu: keeps h0, h1, h2 in registers across all M steps!"""
    var c = Int(block_idx.x) * 128 + Int(thread_idx.x)
    var h0 = conv_st_ptr[unsafe_offset=c]
    var h1 = conv_st_ptr[unsafe_offset=CONV_C + c]
    var h2 = conv_st_ptr[unsafe_offset=2 * CONV_C + c]
    var w4 = w_conv_ptr.unsafe_load[width=4, alignment=16](c * 4)

    var m_int = Int(M)
    var t = 0
    while t < m_int:
        var h3 = Float32(qkvz_ptr[unsafe_offset=t * 12288 + c])
        var conv = h0 * w4[0] + h1 * w4[1] + h2 * w4[2] + h3 * w4[3]
        conv_out_ptr[unsafe_offset=t * CONV_C + c] = conv / (Float32(1.0) + exp(-conv))
        h0 = h1
        h1 = h2
        h2 = h3
        t += 1

    conv_st_ptr[unsafe_offset=c] = h0
    conv_st_ptr[unsafe_offset=CONV_C + c] = h1
    conv_st_ptr[unsafe_offset=2 * CONV_C + c] = h2


def _gdn_recur_chunk_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    conv_out_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_st_ptr: Pointer[Float32, MutAnyOrigin],
    qkvz_ptr: Pointer[BFloat16, MutAnyOrigin],
    ba_ptr: Pointer[BFloat16, MutAnyOrigin],
    ssm_a_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_dt_ptr: Pointer[Float32, MutAnyOrigin],
    ssm_norm_ptr: Pointer[Float32, MutAnyOrigin],
    M: Int32,
):
    """Single-launch M-token L2-hot GDN recurrence (keeps 2 MB ssm_st hot in L2 across all M steps!)."""
    var h = Int(block_idx.x)
    var j = Int(thread_idx.x)
    var wid = j >> 5
    var lane = Int(lane_id())
    var hk = h % H_K
    var q_smem = stack_allocation[D_HEAD, Float32, address_space=AddressSpace.shared]()
    var k_smem = stack_allocation[D_HEAD, Float32, address_space=AddressSpace.shared]()
    var red_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()

    var base = h * (D_HEAD * D_HEAD) + j
    var i_start = (h & 31) * 4
    var ssm_a_h = ssm_a_ptr[unsafe_offset=h]
    var ssm_dt_h = ssm_dt_ptr[unsafe_offset=h]
    var ssm_norm_j = ssm_norm_ptr[unsafe_offset=j]

    var m_int = Int(M)
    var t = 0
    while t < m_int:
        var c_base = t * CONV_C
        var c_q = conv_out_ptr[unsafe_offset=c_base + hk * D_HEAD + j]
        var c_k = conv_out_ptr[unsafe_offset=c_base + 2048 + hk * D_HEAD + j]
        var v_val = conv_out_ptr[unsafe_offset=c_base + 4096 + h * D_HEAD + j]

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

        var ba_base = t * 64
        var beta_raw = Float32(ba_ptr[unsafe_offset=ba_base + h])
        var alpha_raw = Float32(ba_ptr[unsafe_offset=ba_base + 32 + h])
        var beta_val = Float32(1.0) / (Float32(1.0) + exp(-beta_raw))
        var ab = alpha_raw + ssm_dt_h
        var abs_ab = ab if ab >= Float32(0.0) else -ab
        var max_ab = ab if ab >= Float32(0.0) else Float32(0.0)
        var softplus = max_ab + log(Float32(1.0) + exp(-abs_ab))
        var g_val = exp(softplus * ssm_a_h)

        var dot_sk = Float32(0.0)
        var it = 0
        while it < 32:
            var i = (i_start + it * 4) & 127
            var kv = k_smem.unsafe_load[width=4, alignment=16](i)
            var off0 = base + i * D_HEAD
            dot_sk += (
                ssm_st_ptr[unsafe_offset=off0] * kv[0]
                + ssm_st_ptr[unsafe_offset=off0 + D_HEAD] * kv[1]
                + ssm_st_ptr[unsafe_offset=off0 + 2 * D_HEAD] * kv[2]
                + ssm_st_ptr[unsafe_offset=off0 + 3 * D_HEAD] * kv[3]
            )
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
        var o_sq = warp.sum(raw_o * raw_o)
        if lane == 0:
            red_smem[unsafe_offset=wid] = o_sq
        barrier()
        var mean_sq = (
            red_smem[unsafe_offset=0] + red_smem[unsafe_offset=1]
            + red_smem[unsafe_offset=2] + red_smem[unsafe_offset=3]
        ) * Float32(1.0 / 128.0)
        var normed = raw_o * rsqrt(mean_sq + EPS) * ssm_norm_j
        var z_raw = Float32(qkvz_ptr[unsafe_offset=t * 12288 + 8192 + h * D_HEAD + j])
        var z_sig = Float32(1.0) / (Float32(1.0) + exp(-z_raw))
        out_ptr[unsafe_offset=t * Z_DIM + h * D_HEAD + j] = BFloat16(normed * z_sig)
        t += 1


@register("dequant_q5_k_bf16")
struct DequantQ5KBF16:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
    ](output: Z, weight: W, ctx: DeviceContext) raises where (
        Z.dtype == DType.bfloat16 and W.dtype == DType.uint8
    ):
        var out_tt = output.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var K = Int(out_tt.dim[0]())
        var N = Int(out_tt.dim[1]())
        ctx.enqueue_function[_dequant_q5_k_bf16_t_kernel](
            out_tt.unsafe_ptr(), w_tt.unsafe_ptr(), Int32(N), Int32(K),
            grid_dim=((K + 63) // 64, (N + 63) // 64, 1), block_dim=(32, 4, 1),
        )


@register("dequant_q6_k_bf16")
struct DequantQ6KBF16:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
    ](output: Z, weight: W, ctx: DeviceContext) raises where (
        Z.dtype == DType.bfloat16 and W.dtype == DType.uint8
    ):
        var out_tt = output.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var K = Int(out_tt.dim[0]())
        var N = Int(out_tt.dim[1]())
        var row_bytes = Int(w_tt.dim[1]())
        ctx.enqueue_function[_dequant_q6_k_bf16_t_kernel](
            out_tt.unsafe_ptr(), w_tt.unsafe_ptr(), Int32(N), Int32(K), Int32(row_bytes),
            grid_dim=((K + 31) // 32, (N + 63) // 64, 1), block_dim=(32, 4, 1),
        )


@register("qwen4_moe_group_tokens")
struct Qwen4MoEGroupTokens:
    @staticmethod
    def execute[
        O: Output & Tensor & TileTensorable,
        S: Output & Tensor & TileTensorable,
        I: Input & Tensor & TileTensorable,
    ](tile_meta_out: O, sorted_out: S, top_ids: I, ctx: DeviceContext) raises where (
        O.dtype == DType.uint32 and S.dtype == DType.int32 and I.dtype == DType.int32
    ):
        var o_tt = tile_meta_out.to_tile_tensor()
        var s_tt = sorted_out.to_tile_tensor()
        var i_tt = top_ids.to_tile_tensor()
        var n_slots = Int(i_tt.dim[0]())
        ctx.enqueue_function[_moe_group_tokens_256_kernel](
            o_tt.unsafe_ptr(), s_tt.unsafe_ptr(), i_tt.unsafe_ptr(), Int32(n_slots),
            grid_dim=(1, 1, 1), block_dim=(256, 1, 1),
        )


@register("grouped_matmul_iq4_xs_swiglu_sorted")
struct GroupedMatmulIQ4XSSwiGLUSorted:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        X: Input & Tensor & TileTensorable,
        WG: Input & Tensor & TileTensorable,
        WU: Input & Tensor & TileTensorable,
        O: Input & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
    ](
        output: Z, hidden_states: X, w_gate: WG, w_up: WU,
        tile_meta: O, sorted_slots: S, ctx: DeviceContext,
    ) raises where (
        Z.dtype == DType.bfloat16 and X.dtype == DType.bfloat16
        and WG.dtype == DType.uint8 and WU.dtype == DType.uint8
        and O.dtype == DType.uint32 and S.dtype == DType.int32
    ):
        var out_tt = output.to_tile_tensor()
        var x_tt = hidden_states.to_tile_tensor()
        var wg_tt = w_gate.to_tile_tensor()
        var wu_tt = w_up.to_tile_tensor()
        var o_tt = tile_meta.to_tile_tensor()
        var s_tt = sorted_slots.to_tile_tensor()
        var inter = Int(out_tt.dim[1]())
        var K = Int(x_tt.dim[1]())
        var grid_x = (inter + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK
        ctx.enqueue_function[_moe_iq4_xs_swiglu_sorted_kernel](
            out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), wg_tt.unsafe_ptr(), wu_tt.unsafe_ptr(),
            o_tt.unsafe_ptr(), s_tt.unsafe_ptr(), Int32(inter), Int32(K),
            grid_dim=(grid_x, MAX_MOE_TILES, 1), block_dim=(BLOCK_THREADS, 1, 1),
        )


@register("grouped_matmul_q4_k_sorted")
struct GroupedMatmulQ4KSorted:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        X: Input & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
        O: Input & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
    ](
        output: Z, hidden_states: X, weight: W,
        tile_meta: O, sorted_slots: S, ctx: DeviceContext,
    ) raises where (
        Z.dtype == DType.bfloat16 and X.dtype == DType.bfloat16
        and W.dtype == DType.uint8 and O.dtype == DType.uint32 and S.dtype == DType.int32
    ):
        var out_tt = output.to_tile_tensor()
        var x_tt = hidden_states.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var o_tt = tile_meta.to_tile_tensor()
        var s_tt = sorted_slots.to_tile_tensor()
        var N = Int(out_tt.dim[1]())
        var K = Int(x_tt.dim[1]())
        var grid_x = (N + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK
        ctx.enqueue_function[_moe_q4_k_sorted_kernel](
            out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), w_tt.unsafe_ptr(),
            o_tt.unsafe_ptr(), s_tt.unsafe_ptr(), Int32(N), Int32(K),
            grid_dim=(grid_x, MAX_MOE_TILES, 1), block_dim=(BLOCK_THREADS, 1, 1),
        )


@register("qwen4_gdn_prefill_chunk")
struct Qwen4GDNPrefillChunk:
    @staticmethod
    def execute[
        O: Output & Tensor & TileTensorable,
        CS: MutableInput & Tensor & TileTensorable,
        SS: MutableInput & Tensor & TileTensorable,
        CO: MutableInput & Tensor & TileTensorable,
        Q: Input & Tensor & TileTensorable,
        B: Input & Tensor & TileTensorable,
        WC: Input & Tensor & TileTensorable,
        SA: Input & Tensor & TileTensorable,
        DT: Input & Tensor & TileTensorable,
        SN: Input & Tensor & TileTensorable,
    ](
        output: O, conv_state: CS, ssm_state: SS, conv_scratch: CO,
        qkvz: Q, ba: B, w_conv: WC, ssm_a: SA, ssm_dt: DT, ssm_norm: SN,
        ctx: DeviceContext,
    ) raises where (
        O.dtype == DType.bfloat16 and CS.dtype == DType.float32 and SS.dtype == DType.float32
        and CO.dtype == DType.float32 and Q.dtype == DType.bfloat16 and B.dtype == DType.bfloat16
        and WC.dtype == DType.float32 and SA.dtype == DType.float32
        and DT.dtype == DType.float32 and SN.dtype == DType.float32
    ):
        var o_tt = output.to_tile_tensor()
        var cs_tt = conv_state.to_tile_tensor()
        var ss_tt = ssm_state.to_tile_tensor()
        var co_tt = conv_scratch.to_tile_tensor()
        var q_tt = qkvz.to_tile_tensor()
        var b_tt = ba.to_tile_tensor()
        var wc_tt = w_conv.to_tile_tensor()
        var sa_tt = ssm_a.to_tile_tensor()
        var dt_tt = ssm_dt.to_tile_tensor()
        var sn_tt = ssm_norm.to_tile_tensor()
        var M = Int(o_tt.dim[0]())

        ctx.enqueue_function[_gdn_conv_chunk_kernel](
            co_tt.unsafe_ptr(), cs_tt.unsafe_ptr(), q_tt.unsafe_ptr(), wc_tt.unsafe_ptr(), Int32(M),
            grid_dim=(CONV_C // 128, 1, 1), block_dim=(128, 1, 1),
        )
        ctx.enqueue_function[_gdn_recur_chunk_kernel](
            o_tt.unsafe_ptr(), co_tt.unsafe_ptr(), ss_tt.unsafe_ptr(),
            q_tt.unsafe_ptr(), b_tt.unsafe_ptr(), sa_tt.unsafe_ptr(), dt_tt.unsafe_ptr(), sn_tt.unsafe_ptr(),
            Int32(M),
            grid_dim=(H_V, 1, 1), block_dim=(D_HEAD, 1, 1),
        )
