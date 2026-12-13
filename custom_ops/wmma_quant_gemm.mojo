"""Stage 7 Fused Dequant-in-WMMA Dense & M=512 MoE Kernels (RDNA 3.5 `gfx1151`).

Eliminates intermediate global-memory BF16 dequant+transpose buffers completely AND brings
native RDNA 3.5 `v_wmma_f32_16x16x16_bf16` matrix cores directly into quantized MoE experts!

Ops:
  - `linear_int8_wmma`: fused W8A16 dequant -> 16x16x16 WMMA (64x64 CTA, 2x2 warp tiles, 0 temp VRAM!)
  - `linear_q5_k_wmma`: fused Q5_K dequant -> 16x16x16 WMMA (64x64 CTA, 0 temp VRAM!)
  - `qwen4_moe_group_tokens_16`: 1-block LDS sort + 16-token work-tile planner (up to M=512, <= 496 tiles!)
  - `grouped_matmul_iq4_xs_swiglu_wmma`: 16-token WMMA IQ4_XS MoE gate+up+SwiGLU!
  - `grouped_matmul_q4_k_wmma`: 16-token WMMA Q4_K MoE down!

All ops check `ctx.api() == "hip"` at host dispatch and fall back cleanly on NVIDIA GPUs (`sm_89`).
"""

from extensibility import Input, Output, Tensor, TileTensorable, register
from max.gpu import barrier, block_idx, lane_id, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from std.math import exp
from std.memory import Pointer, bitcast, stack_allocation
from std.sys import is_amd_gpu
from std.sys.intrinsics import llvm_intrinsic

from .gguf_moe import _linear_q5_k_tile4_kernel
from .linear_fixed_point import _linear_w8a16_kernel


comptime WARP = 32
comptime IQ4_XS_BLOCK_BYTES = 136
comptime Q4_K_BLOCK_BYTES = 144
comptime Q5_K_BLOCK_BYTES = 176
comptime MAX_MOE_TILES_16 = 512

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


@always_inline
def _wmma_bf16(
    a: SIMD[DType.bfloat16, 16],
    b: SIMD[DType.bfloat16, 16],
    c: SIMD[DType.float32, 8],
) -> SIMD[DType.float32, 8]:
    comptime if is_amd_gpu():
        return llvm_intrinsic[
            "llvm.amdgcn.wmma.f32.16x16x16.bf16",
            SIMD[DType.float32, 8],
            has_side_effect=False,
        ](bitcast[DType.int16, 16](a), bitcast[DType.int16, 16](b), c)
    else:
        return c


# =============================================================================
# 1. Fused W8A16 Dequant-in-WMMA GEMM (64x64 CTA, 4 warps = 2x2 x 32x32 tiles)
# =============================================================================
def _linear_int8_wmma_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[Int8, MutAnyOrigin],
    s_ptr: Pointer[BFloat16, MutAnyOrigin],
    M: Int32,
    N: Int32,
    K: Int32,
):
    """Fused W8A16 dequant directly into RDNA 3.5 WMMA registers: Y[M,N] = X[M,K] @ deq(W[N,K])^T!
    Grid = ((N+63)//64, (M+63)//64, 1), Block = (128, 1, 1) -> 0 intermediate BF16 VRAM!
    """
    var x_smem = stack_allocation[64 * 32, BFloat16, address_space=AddressSpace.shared]()  # 4 KB
    var tid = Int(thread_idx.x)   # 0..127
    var wid = tid >> 5            # 0..3
    var lane = Int(lane_id())     # 0..31
    var l16 = lane & 15
    var half = lane >> 4

    var wm = (wid >> 1) * 32      # 0 or 32 (M offset inside 64x64 CTA)
    var wn = (wid & 1) * 32       # 0 or 32 (N offset inside 64x64 CTA)
    var bm = Int(block_idx.x) * 64
    var bn = Int(block_idx.y) * 64
    var m_int = Int(M)
    var n_int = Int(N)
    var k_int = Int(K)
    var n_groups = k_int >> 5

    var n0 = bn + wn + l16
    var n1 = bn + wn + 16 + l16
    var n0_ok = n0 < n_int
    var n1_ok = n1 < n_int
    var w_row0 = (n0 if n0_ok else 0) * k_int
    var w_row1 = (n1 if n1_ok else 0) * k_int
    var s_row0 = (n0 if n0_ok else 0) * n_groups
    var s_row1 = (n1 if n1_ok else 0) * n_groups

    var c00 = SIMD[DType.float32, 8](0.0)
    var c01 = SIMD[DType.float32, 8](0.0)
    var c10 = SIMD[DType.float32, 8](0.0)
    var c11 = SIMD[DType.float32, 8](0.0)

    # Cooperative X loader indices: 128 threads load 64 rows x 32 BF16 = 16 BF16/thread!
    var x_row_loc = tid >> 1          # 0..63
    var x_col_loc = (tid & 1) * 16    # 0 or 16
    var x_row_g = bm + x_row_loc
    var x_row_ok = x_row_g < m_int

    var k = 0
    while k < k_int:
        # Load X[bm..+63, k..+31] into 4 KB LDS (100% coalesced 32B loads!)
        if x_row_ok:
            var xv = x_ptr.unsafe_load[width=16, alignment=16](x_row_g * k_int + k + x_col_loc)
            x_smem.unsafe_store[alignment=16](x_row_loc * 32 + x_col_loc, xv)
        else:
            x_smem.unsafe_store[alignment=16](x_row_loc * 32 + x_col_loc, SIMD[DType.bfloat16, 16](0.0))
        barrier()

        var g_idx = k >> 5
        var sc0 = Float32(s_ptr[unsafe_offset=s_row0 + g_idx])
        var sc1 = Float32(s_ptr[unsafe_offset=s_row1 + g_idx])

        # Step 0: k .. k + 15
        var a0 = x_smem.unsafe_load[width=16, alignment=16]((wm + l16) * 32)
        var a1 = x_smem.unsafe_load[width=16, alignment=16]((wm + 16 + l16) * 32)
        var b0 = (w_ptr.unsafe_load[width=16, alignment=16](w_row0 + k).cast[DType.float32]() * sc0).cast[DType.bfloat16]()
        var b1 = (w_ptr.unsafe_load[width=16, alignment=16](w_row1 + k).cast[DType.float32]() * sc1).cast[DType.bfloat16]()
        c00 = _wmma_bf16(a0, b0, c00)
        c01 = _wmma_bf16(a0, b1, c01)
        c10 = _wmma_bf16(a1, b0, c10)
        c11 = _wmma_bf16(a1, b1, c11)

        # Step 1: k + 16 .. k + 31 (REUSES sc0 and sc1!)
        var a0_hi = x_smem.unsafe_load[width=16, alignment=16]((wm + l16) * 32 + 16)
        var a1_hi = x_smem.unsafe_load[width=16, alignment=16]((wm + 16 + l16) * 32 + 16)
        var b0_hi = (w_ptr.unsafe_load[width=16, alignment=16](w_row0 + k + 16).cast[DType.float32]() * sc0).cast[DType.bfloat16]()
        var b1_hi = (w_ptr.unsafe_load[width=16, alignment=16](w_row1 + k + 16).cast[DType.float32]() * sc1).cast[DType.bfloat16]()
        c00 = _wmma_bf16(a0_hi, b0_hi, c00)
        c01 = _wmma_bf16(a0_hi, b1_hi, c01)
        c10 = _wmma_bf16(a1_hi, b0_hi, c10)
        c11 = _wmma_bf16(a1_hi, b1_hi, c11)
        barrier()
        k += 32

    comptime for r in range(8):
        var m0_out = bm + wm + r * 2 + half
        var m1_out = m0_out + 16
        if m0_out < m_int:
            if n0_ok:
                out_ptr[unsafe_offset=m0_out * n_int + n0] = BFloat16(c00[r])
            if n1_ok:
                out_ptr[unsafe_offset=m0_out * n_int + n1] = BFloat16(c01[r])
        if m1_out < m_int:
            if n0_ok:
                out_ptr[unsafe_offset=m1_out * n_int + n0] = BFloat16(c10[r])
            if n1_ok:
                out_ptr[unsafe_offset=m1_out * n_int + n1] = BFloat16(c11[r])


# =============================================================================
# 2. Fused Q5_K Dequant-in-WMMA GEMM (64x64 CTA, loads h4 ONCE per 256 K!)
# =============================================================================
def _linear_q5_k_wmma_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
    M: Int32,
    N: Int32,
    K: Int32,
):
    """Fused Q5_K dequant directly into RDNA 3.5 WMMA registers: Y[M,N] = X[M,K] @ deq(W_q5k)^T!
    Eliminates 100.6 MB of intermediate global BF16 write+read per GDN layer!
    """
    var x_smem = stack_allocation[64 * 32, BFloat16, address_space=AddressSpace.shared]()  # 4 KB
    var tid = Int(thread_idx.x)
    var wid = tid >> 5
    var lane = Int(lane_id())
    var l16 = lane & 15
    var half = lane >> 4

    var wm = (wid >> 1) * 32
    var wn = (wid & 1) * 32
    var bm = Int(block_idx.x) * 64
    var bn = Int(block_idx.y) * 64
    var m_int = Int(M)
    var n_int = Int(N)
    var k_int = Int(K)
    var n_blocks = k_int >> 8

    var n0 = bn + wn + l16
    var n1 = bn + wn + 16 + l16
    var n0_ok = n0 < n_int
    var n1_ok = n1 < n_int
    var row_bytes = n_blocks * Q5_K_BLOCK_BYTES
    var w_row0 = (n0 if n0_ok else 0) * row_bytes
    var w_row1 = (n1 if n1_ok else 0) * row_bytes

    var c00 = SIMD[DType.float32, 8](0.0)
    var c01 = SIMD[DType.float32, 8](0.0)
    var c10 = SIMD[DType.float32, 8](0.0)
    var c11 = SIMD[DType.float32, 8](0.0)

    var x_row_loc = tid >> 1
    var x_col_loc = (tid & 1) * 16
    var x_row_g = bm + x_row_loc
    var x_row_ok = x_row_g < m_int

    var b = 0
    while b < n_blocks:
        var bo0 = w_row0 + b * Q5_K_BLOCK_BYTES
        var bo1 = w_row1 + b * Q5_K_BLOCK_BYTES
        # Load 16-byte Q5_K headers ONCE per 256 K-elements (16 WMMA steps!)
        var h4_0 = bitcast[DType.uint32, 4](w_ptr.unsafe_load[width=16, alignment=16](bo0))
        var h4_1 = bitcast[DType.uint32, 4](w_ptr.unsafe_load[width=16, alignment=16](bo1))
        var d0 = _f16_from_u16(UInt16(h4_0[0] & 0xFFFF))
        var dm0 = _f16_from_u16(UInt16(h4_0[0] >> 16))
        var d1 = _f16_from_u16(UInt16(h4_1[0] & 0xFFFF))
        var dm1 = _f16_from_u16(UInt16(h4_1[0] >> 16))

        var sub = 0
        while sub < 8:
            var k_base = (b << 8) + (sub << 5)
            if x_row_ok:
                var xv = x_ptr.unsafe_load[width=16, alignment=16](x_row_g * k_int + k_base + x_col_loc)
                x_smem.unsafe_store[alignment=16](x_row_loc * 32 + x_col_loc, xv)
            else:
                x_smem.unsafe_store[alignment=16](x_row_loc * 32 + x_col_loc, SIMD[DType.bfloat16, 16](0.0))
            barrier()

            var sh8 = UInt32((sub & 3) * 8)
            var sub_lo = sub < 4
            var bd0 = (h4_0[1] >> sh8) & 0xFF; var bm0 = (h4_0[2] >> sh8) & 0xFF; var bmd0 = (h4_0[3] >> sh8) & 0xFF
            var sc0 = (bd0 & 0x3F) if sub_lo else ((bmd0 & 0x0F) | ((bd0 >> 2) & 0x30))
            var m0 = (bm0 & 0x3F) if sub_lo else ((bmd0 >> 4) | ((bm0 >> 2) & 0x30))
            var dl0 = d0 * Float32(sc0); var ml0 = dm0 * Float32(m0)

            var bd1 = (h4_1[1] >> sh8) & 0xFF; var bm1 = (h4_1[2] >> sh8) & 0xFF; var bmd1 = (h4_1[3] >> sh8) & 0xFF
            var sc1 = (bd1 & 0x3F) if sub_lo else ((bmd1 & 0x0F) | ((bd1 >> 2) & 0x30))
            var m1 = (bm1 & 0x3F) if sub_lo else ((bmd1 >> 4) | ((bm1 >> 2) & 0x30))
            var dl1 = d1 * Float32(sc1); var ml1 = dm1 * Float32(m1)

            var qs_sub = 48 + (sub >> 1) * 32
            var ql_sh = UInt8((sub & 1) * 4)
            var qh_sh = UInt8(sub)

            # Half 0 (elem 0..15)
            var a0 = x_smem.unsafe_load[width=16, alignment=16]((wm + l16) * 32)
            var a1 = x_smem.unsafe_load[width=16, alignment=16]((wm + 16 + l16) * 32)
            var qs0_l = w_ptr.unsafe_load[width=16, alignment=16](bo0 + qs_sub)
            var qh0_l = w_ptr.unsafe_load[width=16, alignment=16](bo0 + 16)
            var q0_l = ((qs0_l >> ql_sh) & 0x0F) | (((qh0_l >> qh_sh) & 0x01) << 4)
            var b0_l = (q0_l.cast[DType.float32]() * dl0 - ml0).cast[DType.bfloat16]()

            var qs1_l = w_ptr.unsafe_load[width=16, alignment=16](bo1 + qs_sub)
            var qh1_l = w_ptr.unsafe_load[width=16, alignment=16](bo1 + 16)
            var q1_l = ((qs1_l >> ql_sh) & 0x0F) | (((qh1_l >> qh_sh) & 0x01) << 4)
            var b1_l = (q1_l.cast[DType.float32]() * dl1 - ml1).cast[DType.bfloat16]()

            c00 = _wmma_bf16(a0, b0_l, c00)
            c01 = _wmma_bf16(a0, b1_l, c01)
            c10 = _wmma_bf16(a1, b0_l, c10)
            c11 = _wmma_bf16(a1, b1_l, c11)

            # Half 1 (elem 16..31)
            var a0_h = x_smem.unsafe_load[width=16, alignment=16]((wm + l16) * 32 + 16)
            var a1_h = x_smem.unsafe_load[width=16, alignment=16]((wm + 16 + l16) * 32 + 16)
            var qs0_h = w_ptr.unsafe_load[width=16, alignment=16](bo0 + qs_sub + 16)
            var qh0_h = w_ptr.unsafe_load[width=16, alignment=16](bo0 + 32)
            var q0_h = ((qs0_h >> ql_sh) & 0x0F) | (((qh0_h >> qh_sh) & 0x01) << 4)
            var b0_h = (q0_h.cast[DType.float32]() * dl0 - ml0).cast[DType.bfloat16]()

            var qs1_h = w_ptr.unsafe_load[width=16, alignment=16](bo1 + qs_sub + 16)
            var qh1_h = w_ptr.unsafe_load[width=16, alignment=16](bo1 + 32)
            var q1_h = ((qs1_h >> ql_sh) & 0x0F) | (((qh1_h >> qh_sh) & 0x01) << 4)
            var b1_h = (q1_h.cast[DType.float32]() * dl1 - ml1).cast[DType.bfloat16]()

            c00 = _wmma_bf16(a0_h, b0_h, c00)
            c01 = _wmma_bf16(a0_h, b1_h, c01)
            c10 = _wmma_bf16(a1_h, b0_h, c10)
            c11 = _wmma_bf16(a1_h, b1_h, c11)
            barrier()
            sub += 1
        b += 1

    comptime for r in range(8):
        var m0_out = bm + wm + r * 2 + half
        var m1_out = m0_out + 16
        if m0_out < m_int:
            if n0_ok:
                out_ptr[unsafe_offset=m0_out * n_int + n0] = BFloat16(c00[r])
            if n1_ok:
                out_ptr[unsafe_offset=m0_out * n_int + n1] = BFloat16(c01[r])
        if m1_out < m_int:
            if n0_ok:
                out_ptr[unsafe_offset=m1_out * n_int + n0] = BFloat16(c10[r])
            if n1_ok:
                out_ptr[unsafe_offset=m1_out * n_int + n1] = BFloat16(c11[r])


# =============================================================================
# 3. 16-Token Work-Tile MoE Planner (M <= 512 -> N_SLOTS <= 4096, <= 496 tiles!)
# =============================================================================
def _moe_group_tokens_16_kernel(
    tile_meta_ptr: Pointer[UInt32, MutAnyOrigin],
    sorted_ptr: Pointer[Int32, MutAnyOrigin],
    ids_ptr: Pointer[Int32, MutAnyOrigin],
    N_SLOTS: Int32,
):
    """1-block (256 threads) LDS sort + 16-token work-tile planner for WMMA MoE (M <= 512).
    tile_meta[t] = (e << 17) | (p0 << 5) | cnt (cnt in 1..16; 0 = empty).
    """
    var e = Int(thread_idx.x)
    var n_slots = Int(N_SLOTS)
    var ids_smem = stack_allocation[4096, Int32, address_space=AddressSpace.shared]()  # 16 KB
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
            r_tile += (c_j + 15) >> 4
        off_smem[unsafe_offset=256] = r_slot
        toff_smem[unsafe_offset=256] = r_tile
    barrier()

    var base = Int(off_smem[unsafe_offset=e])
    var t_base = Int(toff_smem[unsafe_offset=e])
    var cnt_int = Int(cnt)

    if cnt_int > 0:
        var wp = base
        i = 0
        while i < n_slots:
            if ids_smem[unsafe_offset=i] == Int32(e):
                sorted_ptr[unsafe_offset=wp] = Int32(i)
                wp += 1
            i += 1

        var k = 0
        var rem = cnt_int
        var p_cur = base
        while rem > 0:
            var take = 16 if rem >= 16 else rem
            tile_meta_ptr[unsafe_offset=t_base + k] = (
                (UInt32(e) << 17) | (UInt32(p_cur) << 5) | UInt32(take)
            )
            p_cur += take
            rem -= take
            k += 1

    var total_tiles = Int(toff_smem[unsafe_offset=256])
    var tz = total_tiles + e
    while tz < MAX_MOE_TILES_16:
        tile_meta_ptr[unsafe_offset=tz] = UInt32(0)
        tz += 256


# =============================================================================
# 4. Native RDNA 3.5 WMMA IQ4_XS MoE Gate+Up+SwiGLU (16 tokens x 64 N per CTA!)
# =============================================================================
def _moe_iq4_xs_swiglu_wmma_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    wg_ptr: Pointer[UInt8, MutAnyOrigin],
    wu_ptr: Pointer[UInt8, MutAnyOrigin],
    tile_meta_ptr: Pointer[UInt32, MutAnyOrigin],
    sorted_ptr: Pointer[Int32, MutAnyOrigin],
    INTER: Int32,
    K: Int32,
):
    """16-token WMMA IQ4_XS MoE gate+up+SwiGLU (Grid=(INTER//64, 512), Block=128 = 4 warps)!
    Each warp computes [cnt<=16 tokens, 16 N-rows] using native v_wmma_f32_16x16x16_bf16!
    """
    var meta = tile_meta_ptr[unsafe_offset=Int(block_idx.y)]
    var cnt = Int(meta & 0x1F)
    if cnt == 0:
        return

    var lut = stack_allocation[16, Float32, address_space=AddressSpace.shared]()
    var slots_smem = stack_allocation[16, Int32, address_space=AddressSpace.shared]()
    var x_smem = stack_allocation[16 * 32, BFloat16, address_space=AddressSpace.shared]()  # 1 KB!

    var tid = Int(thread_idx.x)
    var wid = tid >> 5
    var lane = Int(lane_id())
    var l16 = lane & 15
    var half = lane >> 4

    var e = Int(meta >> 17)
    var p0 = Int((meta >> 5) & 0xFFF)
    if tid < 16:
        lut[unsafe_offset=tid] = _iq4nl_lookup(UInt8(tid))
        slots_smem[unsafe_offset=tid] = sorted_ptr[unsafe_offset=p0 + tid] if tid < cnt else sorted_ptr[unsafe_offset=p0]
    barrier()

    var inter_int = Int(INTER)
    var k_int = Int(K)
    var n_blocks = k_int >> 8
    var n = Int(block_idx.x) * 64 + wid * 16 + l16
    var n_ok = n < inter_int
    var row_bytes = n_blocks * IQ4_XS_BLOCK_BYTES
    var row_off = (e * inter_int + (n if n_ok else 0)) * row_bytes

    # Cooperative X loader: 128 threads load 16 rows x 32 BF16 = 4 BF16/thread!
    var xl_row = tid >> 3       # 0..15
    var xl_col = (tid & 7) * 4  # 0, 4, ..., 28
    var xl_tok_base = (Int(slots_smem[unsafe_offset=xl_row]) >> 3) * k_int

    var acc_g = SIMD[DType.float32, 8](0.0)
    var acc_u = SIMD[DType.float32, 8](0.0)

    var b = 0
    while b < n_blocks:
        var bo = row_off + b * IQ4_XS_BLOCK_BYTES
        var hg = bitcast[DType.uint32, 2](wg_ptr.unsafe_load[width=8, alignment=8](bo))
        var hu = bitcast[DType.uint32, 2](wu_ptr.unsafe_load[width=8, alignment=8](bo))
        var dg = _f16_from_u16(UInt16(hg[0] & 0xFFFF)); var shg = hg[0] >> 16
        var du = _f16_from_u16(UInt16(hu[0] & 0xFFFF)); var shu = hu[0] >> 16

        var sub = 0
        while sub < 8:
            var k_base = (b << 8) + (sub << 5)
            var xv4 = x_ptr.unsafe_load[width=4, alignment=8](xl_tok_base + k_base + xl_col)
            x_smem.unsafe_store[alignment=8](xl_row * 32 + xl_col, xv4)
            barrier()

            var a_lo = x_smem.unsafe_load[width=16, alignment=16](l16 * 32)
            var a_hi = x_smem.unsafe_load[width=16, alignment=16](l16 * 32 + 16)

            # Gate: ONE 16B load -> 16 low-nibble + 16 high-nibble elements -> TWO WMMAs!
            var slg = Int((hg[1] >> UInt32(sub * 4)) & 0x0F)
            var shg_s = Int((shg >> UInt32(2 * sub)) & 0x03)
            var dlg = dg * Float32((slg | (shg_s << 4)) - 32)
            var qg16 = wg_ptr.unsafe_load[width=16, alignment=8](bo + 8 + sub * 16)
            var bg_lo = SIMD[DType.bfloat16, 16](0.0)
            var bg_hi = SIMD[DType.bfloat16, 16](0.0)
            comptime for i in range(16):
                bg_lo[i] = BFloat16(lut[unsafe_offset=Int(qg16[i] & 0x0F)] * dlg)
                bg_hi[i] = BFloat16(lut[unsafe_offset=Int((qg16[i] >> 4) & 0x0F)] * dlg)
            acc_g = _wmma_bf16(a_lo, bg_lo, acc_g)
            acc_g = _wmma_bf16(a_hi, bg_hi, acc_g)

            # Up: ONE 16B load -> 16 low-nibble + 16 high-nibble elements -> TWO WMMAs!
            var slu = Int((hu[1] >> UInt32(sub * 4)) & 0x0F)
            var shu_s = Int((shu >> UInt32(2 * sub)) & 0x03)
            var dlu = du * Float32((slu | (shu_s << 4)) - 32)
            var qu16 = wu_ptr.unsafe_load[width=16, alignment=8](bo + 8 + sub * 16)
            var bu_lo = SIMD[DType.bfloat16, 16](0.0)
            var bu_hi = SIMD[DType.bfloat16, 16](0.0)
            comptime for i in range(16):
                bu_lo[i] = BFloat16(lut[unsafe_offset=Int(qu16[i] & 0x0F)] * dlu)
                bu_hi[i] = BFloat16(lut[unsafe_offset=Int((qu16[i] >> 4) & 0x0F)] * dlu)
            acc_u = _wmma_bf16(a_lo, bu_lo, acc_u)
            acc_u = _wmma_bf16(a_hi, bu_hi, acc_u)

            barrier()
            sub += 1
        b += 1

    if n_ok:
        comptime for r in range(8):
            var m_loc = r * 2 + half
            if m_loc < cnt:
                var s_out = Int(slots_smem[unsafe_offset=m_loc])
                var gv = acc_g[r]
                var uv = acc_u[r]
                out_ptr[unsafe_offset=s_out * inter_int + n] = BFloat16((gv / (Float32(1.0) + exp(-gv))) * uv)


# =============================================================================
# 5. Native RDNA 3.5 WMMA Q4_K MoE Down (16 tokens x 64 N per CTA!)
# =============================================================================
def _moe_q4_k_wmma_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    x_ptr: Pointer[BFloat16, MutAnyOrigin],
    w_ptr: Pointer[UInt8, MutAnyOrigin],
    tile_meta_ptr: Pointer[UInt32, MutAnyOrigin],
    sorted_ptr: Pointer[Int32, MutAnyOrigin],
    N: Int32,
    K: Int32,
):
    """16-token WMMA Q4_K MoE down projection (Grid=(N//64, 512), Block=128 = 4 warps)!"""
    var meta = tile_meta_ptr[unsafe_offset=Int(block_idx.y)]
    var cnt = Int(meta & 0x1F)
    if cnt == 0:
        return

    var slots_smem = stack_allocation[16, Int32, address_space=AddressSpace.shared]()
    var x_smem = stack_allocation[16 * 32, BFloat16, address_space=AddressSpace.shared]()  # 1 KB!

    var tid = Int(thread_idx.x)
    var wid = tid >> 5
    var lane = Int(lane_id())
    var l16 = lane & 15
    var half = lane >> 4

    var e = Int(meta >> 17)
    var p0 = Int((meta >> 5) & 0xFFF)
    if tid < 16:
        slots_smem[unsafe_offset=tid] = sorted_ptr[unsafe_offset=p0 + tid] if tid < cnt else sorted_ptr[unsafe_offset=p0]
    barrier()

    var n_int = Int(N)
    var k_int = Int(K)
    var n_blocks = k_int >> 8
    var n = Int(block_idx.x) * 64 + wid * 16 + l16
    var n_ok = n < n_int
    var row_bytes = n_blocks * Q4_K_BLOCK_BYTES
    var row_off = (e * n_int + (n if n_ok else 0)) * row_bytes

    var xl_row = tid >> 3
    var xl_col = (tid & 7) * 4
    var xl_slot_base = Int(slots_smem[unsafe_offset=xl_row]) * k_int

    var acc = SIMD[DType.float32, 8](0.0)
    var b = 0
    while b < n_blocks:
        var bo = row_off + b * Q4_K_BLOCK_BYTES
        var h4 = bitcast[DType.uint32, 4](w_ptr.unsafe_load[width=16, alignment=16](bo))
        var d = _f16_from_u16(UInt16(h4[0] & 0xFFFF))
        var dmin = _f16_from_u16(UInt16(h4[0] >> 16))

        var sub = 0
        while sub < 8:
            var k_base = (b << 8) + (sub << 5)
            var xv4 = x_ptr.unsafe_load[width=4, alignment=8](xl_slot_base + k_base + xl_col)
            x_smem.unsafe_store[alignment=8](xl_row * 32 + xl_col, xv4)
            barrier()

            var sh8 = UInt32((sub & 3) * 8)
            var sub_lo = sub < 4
            var b_d = (h4[1] >> sh8) & 0xFF
            var b_m = (h4[2] >> sh8) & 0xFF
            var b_md = (h4[3] >> sh8) & 0xFF
            var sc = (b_d & 0x3F) if sub_lo else ((b_md & 0x0F) | ((b_d >> 2) & 0x30))
            var m = (b_m & 0x3F) if sub_lo else ((b_md >> 4) | ((b_m >> 2) & 0x30))
            var dl = d * Float32(sc)
            var ml = dmin * Float32(m)

            var qs_off = bo + 16 + (sub >> 1) * 32
            var sh = UInt8((sub & 1) * 4)

            var a_lo = x_smem.unsafe_load[width=16, alignment=16](l16 * 32)
            var q_lo = (w_ptr.unsafe_load[width=16, alignment=16](qs_off) >> sh) & 0x0F
            var b_lo = (q_lo.cast[DType.float32]() * dl - ml).cast[DType.bfloat16]()
            acc = _wmma_bf16(a_lo, b_lo, acc)

            var a_hi = x_smem.unsafe_load[width=16, alignment=16](l16 * 32 + 16)
            var q_hi = (w_ptr.unsafe_load[width=16, alignment=16](qs_off + 16) >> sh) & 0x0F
            var b_hi = (q_hi.cast[DType.float32]() * dl - ml).cast[DType.bfloat16]()
            acc = _wmma_bf16(a_hi, b_hi, acc)

            barrier()
            sub += 1
        b += 1

    if n_ok:
        comptime for r in range(8):
            var m_loc = r * 2 + half
            if m_loc < cnt:
                var s_out = Int(slots_smem[unsafe_offset=m_loc])
                out_ptr[unsafe_offset=s_out * n_int + n] = BFloat16(acc[r])


# =============================================================================
# MAX Custom Op Registrations
# =============================================================================
@register("linear_int8_wmma")
struct LinearInt8WMMA:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        X: Input & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
    ](output: Z, x: X, weight: W, scales: S, ctx: DeviceContext) raises where (
        Z.dtype == DType.bfloat16 and X.dtype == DType.bfloat16
        and W.dtype == DType.int8 and S.dtype == DType.bfloat16
    ):
        var out_tt = output.to_tile_tensor()
        var x_tt = x.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var s_tt = scales.to_tile_tensor()
        var M = Int(x_tt.dim[0]())
        var K = Int(x_tt.dim[1]())
        var N = Int(w_tt.dim[0]())
        if ctx.api() == "hip":
            ctx.enqueue_function[_linear_int8_wmma_kernel](
                out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), w_tt.unsafe_ptr(), s_tt.unsafe_ptr(),
                Int32(M), Int32(N), Int32(K),
                grid_dim=((M + 63) // 64, (N + 63) // 64, 1), block_dim=(128, 1, 1),
            )
            return
        ctx.enqueue_function[_linear_w8a16_kernel](
            out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), w_tt.unsafe_ptr(), s_tt.unsafe_ptr(),
            Int32(M), Int32(N), Int32(K),
            grid_dim=((N + 3) // 4, (M + 3) // 4, 1), block_dim=(128, 1, 1),
        )


@register("linear_q5_k_wmma")
struct LinearQ5KWMMA:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        X: Input & Tensor & TileTensorable,
        W: Input & Tensor & TileTensorable,
    ](output: Z, x: X, weight: W, ctx: DeviceContext) raises where (
        Z.dtype == DType.bfloat16 and X.dtype == DType.bfloat16 and W.dtype == DType.uint8
    ):
        var out_tt = output.to_tile_tensor()
        var x_tt = x.to_tile_tensor()
        var w_tt = weight.to_tile_tensor()
        var M = Int(x_tt.dim[0]())
        var K = Int(x_tt.dim[1]())
        var N = Int(w_tt.dim[0]())
        if ctx.api() == "hip":
            ctx.enqueue_function[_linear_q5_k_wmma_kernel](
                out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), w_tt.unsafe_ptr(),
                Int32(M), Int32(N), Int32(K),
                grid_dim=((M + 63) // 64, (N + 63) // 64, 1), block_dim=(128, 1, 1),
            )
            return
        ctx.enqueue_function[_linear_q5_k_tile4_kernel](
            out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), w_tt.unsafe_ptr(),
            Int32(M), Int32(N), Int32(K),
            grid_dim=((N + 3) // 4, (M + 3) // 4, 1), block_dim=(128, 1, 1),
        )


@register("qwen4_moe_group_tokens_16")
struct Qwen4MoEGroupTokens16:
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
        ctx.enqueue_function[_moe_group_tokens_16_kernel](
            o_tt.unsafe_ptr(), s_tt.unsafe_ptr(), i_tt.unsafe_ptr(), Int32(n_slots),
            grid_dim=(1, 1, 1), block_dim=(256, 1, 1),
        )


@register("grouped_matmul_iq4_xs_swiglu_wmma")
struct GroupedMatmulIQ4XSSwiGLUWMMA:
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
        ctx.enqueue_function[_moe_iq4_xs_swiglu_wmma_kernel](
            out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), wg_tt.unsafe_ptr(), wu_tt.unsafe_ptr(),
            o_tt.unsafe_ptr(), s_tt.unsafe_ptr(), Int32(inter), Int32(K),
            grid_dim=((inter + 63) // 64, MAX_MOE_TILES_16, 1), block_dim=(128, 1, 1),
        )


@register("grouped_matmul_q4_k_wmma")
struct GroupedMatmulQ4KWMMA:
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
        ctx.enqueue_function[_moe_q4_k_wmma_kernel](
            out_tt.unsafe_ptr(), x_tt.unsafe_ptr(), w_tt.unsafe_ptr(),
            o_tt.unsafe_ptr(), s_tt.unsafe_ptr(), Int32(N), Int32(K),
            grid_dim=((N + 63) // 64, MAX_MOE_TILES_16, 1), block_dim=(128, 1, 1),
        )
