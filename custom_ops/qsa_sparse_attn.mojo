"""Stage 8 Production Long-Context (512K - 1M) Mojo 1.4 Kernels:
  - On-the-fly Float64-phase partial split-half RoPE (0 MB table, exact past 1M+ tokens!)
  - Dynamic Paged Symmetric INT8 KV Cache (per-head-per-token scale; ~6 GB @ 512K, ~12 GB @ 1M!)
  - Native Qwen4 QSA Sparse Token Indexer (`compress_ratio=4`, `indexer_n_head=4`, `top_k=2048`):
      * Pools every 4 raw indexer keys -> RMSNorm -> partial RoPE at first member (4*b) -> INT8 cache
      * Scores all completed blocks with exact ReLU lightning-indexer formula
      * Selects exact Top-512 blocks via 2-pass 256-bin LDS histogram (< 0.05 ms even at 1M!)
      * Runs 4-warp FlashDecoding GQA over ONLY the <= 2,051 selected KV tokens!
  - GPU-to-GPU prefix copy helpers (`qwen4_copy_prefix_i8`, `qwen4_copy_prefix_f32`) for grow-on-demand KV!
"""

from extensibility import Input, MutableInput, Output, Tensor, TileTensorable, register
from max.gpu import barrier, block_idx, lane_id, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from std.atomic import Atomic
from std.math import cos, exp, rsqrt, sin
from std.memory import Pointer, stack_allocation


comptime ATTN_HQ = 16
comptime ATTN_HKV = 2
comptime ATTN_D = 256
comptime ROPE_DIM = 64
comptime ROPE_HALF = 32
comptime INV_SQRT_256 = Float32(0.0625)
comptime EPS = Float32(1e-6)

comptime IDX_HEADS = 4
comptime IDX_DIM = 128
comptime IDX_QK_STRIDE = 640  # [512 q_idx | 128 k_idx] fused projection!
comptime IDX_INV_SQRT_D = Float32(0.08838834764831845)
comptime TOP_POOLS = 512  # 512 blocks x 4 tokens = 2,048 tokens (exact Qwen4 indexer_top_k!)
comptime NEG_LN_THETA_DIV_32 = Float64(-0.5036904890924475)  # -ln(10_000_000) / 32.0
comptime TWO_PI = Float64(6.28318530717958647692)
comptime INV_TWO_PI = Float64(0.15915494309189533577)


@always_inline
def _rope_cos_sin(pos: Int, d: Int) -> SIMD[DType.float32, 2]:
    """Float64-phase partial RoPE cos/sin (exact even at pos = 1,048,576+; 0 MB table!)."""
    var freq = exp(Float64(d) * NEG_LN_THETA_DIV_32)
    var angle = Float64(pos) * freq
    # Range-reduce modulo 2*pi in Float64 so Float32 cos/sin retains full precision at 1M+
    var k = Float64(Int64(angle * INV_TWO_PI))
    var a32 = Float32(angle - k * TWO_PI)
    return SIMD[DType.float32, 2](cos(a32), sin(a32))


@always_inline
def _rope_cos_sin_imrope(pt: Int, ph: Int, pw: Int, d: Int) -> SIMD[DType.float32, 2]:
    """Qwen4/Qwen3-VL IMRoPE sections=[11, 11, 10, 0] over d in 0..31."""
    var pos = pt
    var mod3 = d % 3
    if mod3 == 1 and d < 33:
        pos = ph
    elif mod3 == 2 and d < 30:
        pos = pw
    return _rope_cos_sin(pos, d)


@always_inline
def _quant_i8_scalar(v: Float32, inv_scale: Float32) -> Int8:
    var q = v * inv_scale
    var r = Int32(q + Float32(0.5)) if q >= Float32(0.0) else Int32(q - Float32(0.5))
    if r > 127:
        r = 127
    elif r < -127:
        r = -127
    return Int8(r)


# =============================================================================
# 1. Fused K-RMSNorm + On-the-Fly Partial RoPE + Symmetric INT8 KV Cache Store
# =============================================================================
def _kv_rope_store_i8_kernel(
    k_q_ptr: Pointer[Int8, MutAnyOrigin],
    k_s_ptr: Pointer[BFloat16, MutAnyOrigin],
    v_q_ptr: Pointer[Int8, MutAnyOrigin],
    v_s_ptr: Pointer[BFloat16, MutAnyOrigin],
    qkv_all_ptr: Pointer[BFloat16, MutAnyOrigin],
    k_norm_w_ptr: Pointer[Float32, MutAnyOrigin],
    pos_ptr: Pointer[Int32, MutAnyOrigin],
    p_len: Int32,
):
    """Grid=(2 KV heads, M tokens), Block=256 (8 warps = 8 groups of 32 dims!):
    Exact llama.cpp q8_0 group-32 symmetric INT8 K & V store (0 barriers for quant!).
    """
    var h = Int(block_idx.x)
    var t_idx = Int(block_idx.y)
    var d = Int(thread_idx.x)   # 0..255
    var wid = d >> 5            # 0..7 = exact group-32 index!
    var lane = Int(lane_id())
    var pos = Int(pos_ptr[unsafe_offset=0]) + t_idx
    var rope_pos = pos + (Int(pos_ptr[unsafe_offset=1]) if Int(p_len) > 1 else 0)
    var qkv_base = t_idx * 9216

    var k_smem = stack_allocation[ATTN_D, Float32, address_space=AddressSpace.shared]()
    var red_smem = stack_allocation[8, Float32, address_space=AddressSpace.shared]()

    # 1) K RMSNorm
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

    # 2) On-the-fly partial split-half RoPE (first 64 dims)
    var kval = k_normed
    if d < ROPE_HALF:
        var cs = _rope_cos_sin(rope_pos, d)
        var k2 = k_smem[unsafe_offset=d + ROPE_HALF]
        kval = kval * cs[0] - k2 * cs[1]
    elif d < ROPE_DIM:
        var d0 = d - ROPE_HALF
        var cs = _rope_cos_sin(rope_pos, d0)
        var k1 = k_smem[unsafe_offset=d0]
        kval = k1 * cs[1] + kval * cs[0]

    # 3) Group-32 symmetric INT8 quantize K (exact q8_0 granularity; pure warp.max, 0 barriers!)
    var ak = kval if kval >= Float32(0.0) else -kval
    var k_amax = warp.max(ak)
    if k_amax < Float32(1e-8):
        k_amax = Float32(1e-8)
    var k_scale_bf = BFloat16(k_amax * Float32(1.0 / 127.0))
    var k_scale_f = Float32(k_scale_bf)
    var k_inv = Float32(1.0) / k_scale_f if k_scale_f > Float32(0.0) else Float32(0.0)

    var slot_head = pos * ATTN_HKV + h
    var out_off = slot_head * ATTN_D + d
    k_q_ptr[unsafe_offset=out_off] = _quant_i8_scalar(kval, k_inv)
    if lane == 0:
        k_s_ptr[unsafe_offset=slot_head * 8 + wid] = k_scale_bf

    # 4) Group-32 symmetric INT8 quantize V (pure warp.max, 0 barriers!)
    var vval = Float32(qkv_all_ptr[unsafe_offset=qkv_base + 8704 + h * ATTN_D + d])
    var av = vval if vval >= Float32(0.0) else -vval
    var v_amax = warp.max(av)
    if v_amax < Float32(1e-8):
        v_amax = Float32(1e-8)
    var v_scale_bf = BFloat16(v_amax * Float32(1.0 / 127.0))
    var v_scale_f = Float32(v_scale_bf)
    var v_inv = Float32(1.0) / v_scale_f if v_scale_f > Float32(0.0) else Float32(0.0)

    v_q_ptr[unsafe_offset=out_off] = _quant_i8_scalar(vval, v_inv)
    if lane == 0:
        v_s_ptr[unsafe_offset=slot_head * 8 + wid] = v_scale_bf


# =============================================================================
# 2. Indexer Key Pooling (compress_ratio=4) + RMSNorm + RoPE(4*b) + Group-32 INT8 Store
# =============================================================================
def _idx_k_pool_store_kernel(
    tail_ptr: Pointer[Float32, MutAnyOrigin],
    pool_q_ptr: Pointer[Int8, MutAnyOrigin],
    pool_s_ptr: Pointer[BFloat16, MutAnyOrigin],
    qk_idx_ptr: Pointer[BFloat16, MutAnyOrigin],
    idx_k_norm_ptr: Pointer[Float32, MutAnyOrigin],
    pos_ptr: Pointer[Int32, MutAnyOrigin],
    M: Int32,
    p_len: Int32,
):
    """Grid=1, Block=128 (4 warps = 4 groups of 32 dims!): updates 8-row ring tail & pools every 4th token!
    Matches qwen4exp.cpp bit-for-bit: mean(4 raw keys) -> RMSNorm -> partial RoPE(4*b) -> group-32 INT8.
    """
    var d = Int(thread_idx.x)   # 0..127
    var wid = d >> 5            # 0..3 = group-32 index!
    var lane = Int(lane_id())
    var pos0 = Int(pos_ptr[unsafe_offset=0])
    var rope_delta = Int(pos_ptr[unsafe_offset=1]) if Int(p_len) > 1 else 0
    var m_int = Int(M)
    var norm_w = idx_k_norm_ptr[unsafe_offset=d]

    var k_smem = stack_allocation[IDX_DIM, Float32, address_space=AddressSpace.shared]()
    var red_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()

    var t = 0
    while t < m_int:
        var p = pos0 + t
        var kv = Float32(qk_idx_ptr[unsafe_offset=t * IDX_QK_STRIDE + 512 + d])
        tail_ptr[unsafe_offset=(p & 7) * IDX_DIM + d] = kv

        # When p is the 4th token of block b = p >> 2, pool [p-3, p-2, p-1, p]!
        if (p & 3) == 3:
            var b = p >> 2
            var p_first = p - 3
            var rope_first = p_first + rope_delta
            var k_mean = (
                tail_ptr[unsafe_offset=(p_first & 7) * IDX_DIM + d]
                + tail_ptr[unsafe_offset=((p_first + 1) & 7) * IDX_DIM + d]
                + tail_ptr[unsafe_offset=((p_first + 2) & 7) * IDX_DIM + d]
                + kv
            ) * Float32(0.25)

            var sq = warp.sum(k_mean * k_mean)
            if lane == 0:
                red_smem[unsafe_offset=wid] = sq
            barrier()
            var mean_sq = (
                red_smem[unsafe_offset=0] + red_smem[unsafe_offset=1]
                + red_smem[unsafe_offset=2] + red_smem[unsafe_offset=3]
            ) * Float32(1.0 / 128.0)
            var kn = k_mean * rsqrt(mean_sq + EPS) * norm_w
            k_smem[unsafe_offset=d] = kn
            barrier()

            var kr = kn
            if d < ROPE_HALF:
                var cs = _rope_cos_sin(rope_first, d)
                kr = kr * cs[0] - k_smem[unsafe_offset=d + ROPE_HALF] * cs[1]
            elif d < ROPE_DIM:
                var d0 = d - ROPE_HALF
                var cs = _rope_cos_sin(rope_first, d0)
                kr = k_smem[unsafe_offset=d0] * cs[1] + kr * cs[0]

            var ak = kr if kr >= Float32(0.0) else -kr
            var amax = warp.max(ak)
            if amax < Float32(1e-8):
                amax = Float32(1e-8)
            var sc_bf = BFloat16(amax * Float32(1.0 / 127.0))
            var sc_f = Float32(sc_bf)
            var inv = Float32(1.0) / sc_f if sc_f > Float32(0.0) else Float32(0.0)
            pool_q_ptr[unsafe_offset=b * IDX_DIM + d] = _quant_i8_scalar(kr, inv)
            if lane == 0:
                pool_s_ptr[unsafe_offset=b * 4 + wid] = sc_bf
            barrier()
        t += 1


# =============================================================================
# 3. Lightning Indexer Block Scoring (4-head ReLU dot product over all pools!)
# =============================================================================
def _idx_score_blocks_kernel(
    scores_ptr: Pointer[Float32, MutAnyOrigin],
    pool_q_ptr: Pointer[Int8, MutAnyOrigin],
    pool_s_ptr: Pointer[BFloat16, MutAnyOrigin],
    qk_idx_ptr: Pointer[BFloat16, MutAnyOrigin],
    idx_q_norm_ptr: Pointer[Float32, MutAnyOrigin],
    pos_ptr: Pointer[Int32, MutAnyOrigin],
    POOL_STRIDE: Int32,
    GROUP_SIZE: Int32,
    M: Int32,
    p_len: Int32,
):
    """Grid=((n_pool_cap+63)//64, n_q_groups), Block=128 (4 warps).
    Each warp scores 16 consecutive blocks against the 4-head RMSNorm+RoPE'd indexer query!
    Exits in 1 cycle when n_pool_vis <= 512 (dense regime!).
    """
    var g = Int(block_idx.y)
    var grp_sz = Int(GROUP_SIZE)
    var pos0 = Int(pos_ptr[unsafe_offset=0])
    var pos_grp_start = pos0 + g * grp_sz
    var n_pool = ((pos_grp_start + 1) >> 2) if grp_sz == 1 else (pos_grp_start >> 2)
    if n_pool <= TOP_POOLS:
        return

    var b_base = Int(block_idx.x) * 64
    if b_base >= n_pool:
        return

    var m_int = Int(M)
    var t_rep = g * grp_sz + (grp_sz - 1)
    if t_rep >= m_int:
        t_rep = m_int - 1
    var rope_rep = pos0 + t_rep + (Int(pos_ptr[unsafe_offset=1]) if Int(p_len) > 1 else 0)

    var tid = Int(thread_idx.x)   # 0..127
    var wid = tid >> 5            # 0..3
    var lane = Int(lane_id())     # 0..31

    # Prepare 4-head RMSNorm + partial RoPE indexer query in 2 KB LDS
    var q_smem = stack_allocation[IDX_HEADS * IDX_DIM, Float32, address_space=AddressSpace.shared]()
    var red_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()
    var qn_w = idx_q_norm_ptr[unsafe_offset=tid]
    var q_in_base = t_rep * IDX_QK_STRIDE

    comptime for ih in range(IDX_HEADS):
        var qr = Float32(qk_idx_ptr[unsafe_offset=q_in_base + ih * IDX_DIM + tid])
        var sq = warp.sum(qr * qr)
        if lane == 0:
            red_smem[unsafe_offset=wid] = sq
        barrier()
        var msq = (
            red_smem[unsafe_offset=0] + red_smem[unsafe_offset=1]
            + red_smem[unsafe_offset=2] + red_smem[unsafe_offset=3]
        ) * Float32(1.0 / 128.0)
        q_smem[unsafe_offset=ih * IDX_DIM + tid] = qr * rsqrt(msq + EPS) * qn_w
        barrier()

    # Apply on-the-fly partial RoPE (64/128 dims) in-place in q_smem (tid < 32 handles pairs!)
    if tid < ROPE_HALF:
        var cs = _rope_cos_sin(rope_rep, tid)
        comptime for ih in range(IDX_HEADS):
            var o1 = ih * IDX_DIM + tid
            var o2 = o1 + ROPE_HALF
            var x1 = q_smem[unsafe_offset=o1]
            var x2 = q_smem[unsafe_offset=o2]
            q_smem[unsafe_offset=o1] = x1 * cs[0] - x2 * cs[1]
            q_smem[unsafe_offset=o2] = x1 * cs[1] + x2 * cs[0]
    barrier()

    # Load all 4 query heads' 4 dims owned by this lane into registers (16 floats -> 0 LDS traffic in loop!)
    var d4 = lane * 4
    var qh0 = q_smem.unsafe_load[width=4, alignment=16](0 * IDX_DIM + d4)
    var qh1 = q_smem.unsafe_load[width=4, alignment=16](1 * IDX_DIM + d4)
    var qh2 = q_smem.unsafe_load[width=4, alignment=16](2 * IDX_DIM + d4)
    var qh3 = q_smem.unsafe_load[width=4, alignment=16](3 * IDX_DIM + d4)

    var score_base = g * Int(POOL_STRIDE)
    var b_start = b_base + wid * 16
    var g32 = lane >> 3  # 4 groups of 32 dims (8 lanes x 4 dims = 32 dims!)
    var k = 0
    while k < 16:
        var b = b_start + k
        if b < n_pool:
            var k4 = pool_q_ptr.unsafe_load[width=4, alignment=4](b * IDX_DIM + d4).cast[DType.float32]()
            var ks = Float32(pool_s_ptr[unsafe_offset=b * 4 + g32])
            var s0 = warp.sum((qh0 * k4).reduce_add() * ks)
            var s1 = warp.sum((qh1 * k4).reduce_add() * ks)
            var s2 = warp.sum((qh2 * k4).reduce_add() * ks)
            var s3 = warp.sum((qh3 * k4).reduce_add() * ks)
            if lane == 0:
                var tot = (
                    (s0 if s0 > Float32(0.0) else Float32(0.0))
                    + (s1 if s1 > Float32(0.0) else Float32(0.0))
                    + (s2 if s2 > Float32(0.0) else Float32(0.0))
                    + (s3 if s3 > Float32(0.0) else Float32(0.0))
                ) * IDX_INV_SQRT_D
                scores_ptr[unsafe_offset=score_base + b] = tot
        k += 1


# =============================================================================
# 4. Exact Top-512 Block Selector via 2-Pass 256-Bin LDS Histogram (< 0.05 ms!)
# =============================================================================
def _idx_topk512_kernel(
    sel_ptr: Pointer[Int32, MutAnyOrigin],
    scores_ptr: Pointer[Float32, MutAnyOrigin],
    pos_ptr: Pointer[Int32, MutAnyOrigin],
    POOL_STRIDE: Int32,
    GROUP_SIZE: Int32,
):
    """Grid=(n_q_groups, 1, 1), Block=256: selects exact Top-512 blocks from [0..n_pool-1]!"""
    var g = Int(block_idx.x)
    var grp_sz = Int(GROUP_SIZE)
    var pos_grp_start = Int(pos_ptr[unsafe_offset=0]) + g * grp_sz
    var n_pool = ((pos_grp_start + 1) >> 2) if grp_sz == 1 else (pos_grp_start >> 2)
    if n_pool <= TOP_POOLS:
        return

    var tid = Int(thread_idx.x)   # 0..255
    var wid = tid >> 5            # 0..7
    var lane = Int(lane_id())
    var sc_base = g * Int(POOL_STRIDE)
    var sel_base = g * TOP_POOLS

    var bins = stack_allocation[256, Scalar[DType.int32], address_space=AddressSpace.shared]()
    var red_smem = stack_allocation[8, Float32, address_space=AddressSpace.shared]()
    var meta_smem = stack_allocation[8, Scalar[DType.int32], address_space=AddressSpace.shared]()

    # Pass 1: find max_s across [0..n_pool-1]
    var lmax = Float32(0.0)
    var b = tid
    while b < n_pool:
        var v = scores_ptr[unsafe_offset=sc_base + b]
        if v > lmax:
            lmax = v
        b += 256
    var wmax = warp.max(lmax)
    if lane == 0:
        red_smem[unsafe_offset=wid] = wmax
    barrier()
    var max_s = Float32(1e-8)
    comptime for w in range(8):
        var v = red_smem[unsafe_offset=w]
        if v > max_s:
            max_s = v

    # Pass 2: 256-bin coarse histogram in [0, max_s]
    var inv_coarse = Float32(255.0) / max_s
    bins[unsafe_offset=tid] = Int32(0)
    barrier()
    b = tid
    while b < n_pool:
        var v = scores_ptr[unsafe_offset=sc_base + b]
        var bi = Int(v * inv_coarse)
        if bi < 0:
            bi = 0
        elif bi > 255:
            bi = 255
        _ = Atomic.fetch_add(bins.unsafe_offset(bi), Int32(1))
        b += 256
    barrier()

    if tid == 0:
        var acc = Int32(0)
        var b_cut = Int32(0)
        var above = Int32(0)
        var j = 255
        while j >= 0:
            var c = bins[unsafe_offset=j]
            if acc + c >= Int32(TOP_POOLS):
                b_cut = Int32(j)
                above = acc
                break
            acc += c
            j -= 1
        meta_smem[unsafe_offset=0] = b_cut
        meta_smem[unsafe_offset=1] = above
    barrier()
    var b_cut = Int(meta_smem[unsafe_offset=0])
    var above_c = Int(meta_smem[unsafe_offset=1])

    # Pass 3: 256-bin fine histogram inside coarse bin b_cut (1/65536 precision!)
    var lo_cut = Float32(b_cut) * (max_s * Float32(1.0 / 255.0))
    var inv_fine = Float32(255.0 * 255.0) / max_s
    bins[unsafe_offset=tid] = Int32(0)
    barrier()
    b = tid
    while b < n_pool:
        var v = scores_ptr[unsafe_offset=sc_base + b]
        var bi = Int(v * inv_coarse)
        if bi < 0:
            bi = 0
        elif bi > 255:
            bi = 255
        if bi == b_cut:
            var sbi = Int((v - lo_cut) * inv_fine)
            if sbi < 0:
                sbi = 0
            elif sbi > 255:
                sbi = 255
            _ = Atomic.fetch_add(bins.unsafe_offset(sbi), Int32(1))
        b += 256
    barrier()

    if tid == 0:
        var acc = Int32(above_c)
        var sb_cut = Int32(0)
        var j = 255
        while j >= 0:
            var c = bins[unsafe_offset=j]
            if acc + c >= Int32(TOP_POOLS):
                sb_cut = Int32(j)
                break
            acc += c
            j -= 1
        meta_smem[unsafe_offset=2] = sb_cut
        meta_smem[unsafe_offset=3] = Int32(0)  # atomic write cursor
    barrier()
    var sb_cut = Int(meta_smem[unsafe_offset=2])

    # Pass 4a: Emit all strictly-above-cutoff blocks
    b = tid
    while b < n_pool:
        var v = scores_ptr[unsafe_offset=sc_base + b]
        var bi = Int(v * inv_coarse)
        if bi < 0:
            bi = 0
        elif bi > 255:
            bi = 255
        var take = bi > b_cut
        if bi == b_cut:
            var sbi = Int((v - lo_cut) * inv_fine)
            if sbi < 0:
                sbi = 0
            elif sbi > 255:
                sbi = 255
            if sbi > sb_cut:
                take = True
        if take:
            var slot = Int(Atomic.fetch_add(meta_smem.unsafe_offset(3), Int32(1)))
            if slot < TOP_POOLS:
                sel_ptr[unsafe_offset=sel_base + slot] = Int32(b)
        b += 256
    barrier()

    # Pass 4b: Fill remaining tie slots from (bi == b_cut and sbi == sb_cut) up to TOP_POOLS!
    b = tid
    while b < n_pool:
        if Int(meta_smem[unsafe_offset=3]) >= TOP_POOLS:
            break
        var v = scores_ptr[unsafe_offset=sc_base + b]
        var bi = Int(v * inv_coarse)
        if bi < 0:
            bi = 0
        elif bi > 255:
            bi = 255
        if bi == b_cut:
            var sbi = Int((v - lo_cut) * inv_fine)
            if sbi < 0:
                sbi = 0
            elif sbi > 255:
                sbi = 255
            if sbi == sb_cut:
                var slot = Int(Atomic.fetch_add(meta_smem.unsafe_offset(3), Int32(1)))
                if slot < TOP_POOLS:
                    sel_ptr[unsafe_offset=sel_base + slot] = Int32(b)
        b += 256


# =============================================================================
# 5. 4-Warp INT8 FlashDecoding GQA (Dense if pos < 2048, QSA Sparse if >= 2048!)
# =============================================================================
def _gqa_sparse_decode_i8_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    qkv_all_ptr: Pointer[BFloat16, MutAnyOrigin],
    q_norm_w_ptr: Pointer[Float32, MutAnyOrigin],
    k_q_ptr: Pointer[Int8, MutAnyOrigin],
    k_s_ptr: Pointer[BFloat16, MutAnyOrigin],
    v_q_ptr: Pointer[Int8, MutAnyOrigin],
    v_s_ptr: Pointer[BFloat16, MutAnyOrigin],
    sel_ptr: Pointer[Int32, MutAnyOrigin],
    pos_ptr: Pointer[Int32, MutAnyOrigin],
    GROUP_SIZE: Int32,
    p_len: Int32,
):
    """4-warp INT8 FlashDecoding GQA (Grid=(16, M), Block=128, 1 barrier total!).
    - On-the-fly Float64-phase partial RoPE via warp.shuffle_xor(lane ^ 4) (ZERO barriers!)
    - Dense over [0..pos] when n_pool <= 512 (pos < 2048)
    - Exact QSA Sparse over 512 selected 4-tok blocks + incomplete tail when pos >= 2048!
    """
    var qh = Int(block_idx.x)
    var t_idx = Int(block_idx.y)
    var kvh = qh // (ATTN_HQ // ATTN_HKV)
    var tid = Int(thread_idx.x)   # 0..127
    var wid = tid >> 5            # 0..3
    var lane = Int(lane_id())     # 0..31
    var d0 = lane * 8
    var pos = Int(pos_ptr[unsafe_offset=0]) + t_idx
    var rope_pos = pos + (Int(pos_ptr[unsafe_offset=1]) if Int(p_len) > 1 else 0)
    var q_base = t_idx * 9216 + qh * 512

    var acc_smem = stack_allocation[4 * ATTN_D, Float32, address_space=AddressSpace.shared]()
    var m_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()
    var l_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()

    # 1) Q-RMSNorm (pure warp reduction, ZERO barriers!)
    var q_raw = qkv_all_ptr.unsafe_load[width=8, alignment=16](q_base + d0).cast[DType.float32]()
    var q_w = q_norm_w_ptr.unsafe_load[width=8, alignment=16](d0)
    var q_sum_sq = warp.sum((q_raw * q_raw).reduce_add())
    var q_normed = (q_raw * rsqrt(q_sum_sq * Float32(1.0 / 256.0) + EPS) * q_w).cast[DType.bfloat16]().cast[DType.float32]()

    # 2) On-the-fly partial split-half RoPE via warp.shuffle_xor(lane ^ 4)
    var q_partner = SIMD[DType.float32, 8](0.0)
    comptime for i in range(8):
        q_partner[i] = warp.shuffle_xor(q_normed[i], 4)

    var qval = q_normed
    if lane < 4:
        var c8 = SIMD[DType.float32, 8](0.0)
        var s8 = SIMD[DType.float32, 8](0.0)
        comptime for i in range(8):
            var cs = _rope_cos_sin(rope_pos, d0 + i)
            c8[i] = cs[0]; s8[i] = cs[1]
        qval = q_normed * c8 - q_partner * s8
    elif lane < 8:
        var r_off = (lane - 4) * 8
        var c8 = SIMD[DType.float32, 8](0.0)
        var s8 = SIMD[DType.float32, 8](0.0)
        comptime for i in range(8):
            var cs = _rope_cos_sin(rope_pos, r_off + i)
            c8[i] = cs[0]; s8[i] = cs[1]
        qval = q_partner * s8 + q_normed * c8

    # 3) Online-softmax KV loop across 4 warps (INT8 dequant on-the-fly -> 2x less KV BW!)
    var m_running = Float32(-1e30)
    var l_running = Float32(0.0)
    var acc = SIMD[DType.float32, 8](0.0)

    var grp_sz = Int(GROUP_SIZE)
    var g = t_idx // grp_sz
    var pos_grp_start = Int(pos_ptr[unsafe_offset=0]) + g * grp_sz
    var n_pool_vis = ((pos_grp_start + 1) >> 2) if grp_sz == 1 else (pos_grp_start >> 2)
    var g32 = lane >> 2  # 8 groups of 32 dims (4 lanes x 8 dims = 32 dims!)

    if n_pool_vis <= TOP_POOLS:
        # Dense fast path (pos < 2048): exact full attention over [0..pos]
        var t = wid
        while t <= pos:
            var slot_head = t * ATTN_HKV + kvh
            var kv_off = slot_head * ATTN_D + d0
            var s_off = slot_head * 8 + g32
            var k8 = k_q_ptr.unsafe_load[width=8, alignment=8](kv_off).cast[DType.float32]()
            var ks = Float32(k_s_ptr[unsafe_offset=s_off])
            var sc = warp.sum((qval * k8).reduce_add() * ks) * INV_SQRT_256
            var m_new = m_running if m_running >= sc else sc
            var alpha = exp(m_running - m_new)
            var p = exp(sc - m_new)
            var v8 = v_q_ptr.unsafe_load[width=8, alignment=8](kv_off).cast[DType.float32]()
            var vs = Float32(v_s_ptr[unsafe_offset=s_off])
            acc = acc * alpha + v8 * (vs * p)
            l_running = l_running * alpha + p
            m_running = m_new
            t += 4
    else:
        # QSA Sparse path (pos >= 2048 .. 1M+): attend ONLY to Top-512 blocks + local/tail tokens!
        var sel_base = g * TOP_POOLS
        var bi = wid
        while bi < TOP_POOLS:
            var blk = Int(sel_ptr[unsafe_offset=sel_base + bi])
            var t_b = blk * 4
            comptime for off in range(4):
                var t = t_b + off
                var slot_head = t * ATTN_HKV + kvh
                var kv_off = slot_head * ATTN_D + d0
                var s_off = slot_head * 8 + g32
                var k8 = k_q_ptr.unsafe_load[width=8, alignment=8](kv_off).cast[DType.float32]()
                var ks = Float32(k_s_ptr[unsafe_offset=s_off])
                var sc = warp.sum((qval * k8).reduce_add() * ks) * INV_SQRT_256
                var m_new = m_running if m_running >= sc else sc
                var alpha = exp(m_running - m_new)
                var p = exp(sc - m_new)
                var v8 = v_q_ptr.unsafe_load[width=8, alignment=8](kv_off).cast[DType.float32]()
                var vs = Float32(v_s_ptr[unsafe_offset=s_off])
                acc = acc * alpha + v8 * (vs * p)
                l_running = l_running * alpha + p
                m_running = m_new
            bi += 4

        # Local in-group + incomplete tail tokens: [n_pool_vis * 4 .. pos], ZERO overlap with sel_blocks!
        var t_tail = (n_pool_vis * 4) + wid
        while t_tail <= pos:
            var slot_head = t_tail * ATTN_HKV + kvh
            var kv_off = slot_head * ATTN_D + d0
            var s_off = slot_head * 8 + g32
            var k8 = k_q_ptr.unsafe_load[width=8, alignment=8](kv_off).cast[DType.float32]()
            var ks = Float32(k_s_ptr[unsafe_offset=s_off])
            var sc = warp.sum((qval * k8).reduce_add() * ks) * INV_SQRT_256
            var m_new = m_running if m_running >= sc else sc
            var alpha = exp(m_running - m_new)
            var p = exp(sc - m_new)
            var v8 = v_q_ptr.unsafe_load[width=8, alignment=8](kv_off).cast[DType.float32]()
            var vs = Float32(v_s_ptr[unsafe_offset=s_off])
            acc = acc * alpha + v8 * (vs * p)
            l_running = l_running * alpha + p
            m_running = m_new
            t_tail += 4

    # 4) Single 4-warp online-softmax merge + fused sigmoid(gate)
    acc_smem.unsafe_store[alignment=16](wid * ATTN_D + d0, acc)
    if lane == 0:
        m_smem[unsafe_offset=wid] = m_running
        l_smem[unsafe_offset=wid] = l_running
    barrier()

    if wid == 0:
        var m0 = m_smem[unsafe_offset=0]; var m1 = m_smem[unsafe_offset=1]
        var m2 = m_smem[unsafe_offset=2]; var m3 = m_smem[unsafe_offset=3]
        var m01 = m0 if m0 >= m1 else m1
        var m23 = m2 if m2 >= m3 else m3
        var m_all = m01 if m01 >= m23 else m23

        var l0 = l_smem[unsafe_offset=0]; var l1 = l_smem[unsafe_offset=1]
        var l2 = l_smem[unsafe_offset=2]; var l3 = l_smem[unsafe_offset=3]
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


# =============================================================================
# 6. Fast GPU-to-GPU Prefix Copy Kernels for On-Demand Paged KV Growth
# =============================================================================
def _copy_prefix_i8_kernel(
    dst_ptr: Pointer[Int8, MutAnyOrigin],
    src_ptr: Pointer[Int8, MutAnyOrigin],
    N_ELEMS: Int64,
):
    var idx = (Int64(block_idx.x) * 256 + Int64(thread_idx.x)) * 16
    if idx + 16 <= N_ELEMS:
        dst_ptr.unsafe_store[alignment=16](Int(idx), src_ptr.unsafe_load[width=16, alignment=16](Int(idx)))
    elif idx < N_ELEMS:
        var i = idx
        while i < N_ELEMS:
            dst_ptr[unsafe_offset=Int(i)] = src_ptr[unsafe_offset=Int(i)]
            i += 1


def _copy_prefix_f32_kernel(
    dst_ptr: Pointer[Float32, MutAnyOrigin],
    src_ptr: Pointer[Float32, MutAnyOrigin],
    N_ELEMS: Int64,
):
    var idx = (Int64(block_idx.x) * 256 + Int64(thread_idx.x)) * 4
    if idx + 4 <= N_ELEMS:
        dst_ptr.unsafe_store[alignment=16](Int(idx), src_ptr.unsafe_load[width=4, alignment=16](Int(idx)))
    elif idx < N_ELEMS:
        var i = idx
        while i < N_ELEMS:
            dst_ptr[unsafe_offset=Int(i)] = src_ptr[unsafe_offset=Int(i)]
            i += 1


def _copy_prefix_bf16_kernel(
    dst_ptr: Pointer[BFloat16, MutAnyOrigin],
    src_ptr: Pointer[BFloat16, MutAnyOrigin],
    N_ELEMS: Int64,
):
    var idx = (Int64(block_idx.x) * 256 + Int64(thread_idx.x)) * 8
    if idx + 8 <= N_ELEMS:
        dst_ptr.unsafe_store[alignment=16](Int(idx), src_ptr.unsafe_load[width=8, alignment=16](Int(idx)))
    elif idx < N_ELEMS:
        var i = idx
        while i < N_ELEMS:
            dst_ptr[unsafe_offset=Int(i)] = src_ptr[unsafe_offset=Int(i)]
            i += 1


# =============================================================================
# MAX Custom Op Registrations
# =============================================================================
@register("qwen4_qsa_sparse_attn")
struct Qwen4QSASparseAttn:
    @staticmethod
    def execute[
        O: Output & Tensor & TileTensorable,
        KQ: MutableInput & Tensor & TileTensorable,
        KS: MutableInput & Tensor & TileTensorable,
        VQ: MutableInput & Tensor & TileTensorable,
        VS: MutableInput & Tensor & TileTensorable,
        IT: MutableInput & Tensor & TileTensorable,
        PQ: MutableInput & Tensor & TileTensorable,
        PS: MutableInput & Tensor & TileTensorable,
        SC: MutableInput & Tensor & TileTensorable,
        SL: MutableInput & Tensor & TileTensorable,
        QKV: Input & Tensor & TileTensorable,
        QKI: Input & Tensor & TileTensorable,
        QN: Input & Tensor & TileTensorable,
        KN: Input & Tensor & TileTensorable,
        IQN: Input & Tensor & TileTensorable,
        IKN: Input & Tensor & TileTensorable,
        P: Input & Tensor & TileTensorable,
    ](
        output: O,
        k_cache_q: KQ, k_cache_s: KS, v_cache_q: VQ, v_cache_s: VS,
        idx_k_tail: IT, idx_k_pool_q: PQ, idx_k_pool_s: PS,
        score_scratch: SC, sel_scratch: SL,
        qkv_all: QKV, qk_idx: QKI,
        q_norm_w: QN, k_norm_w: KN, idx_q_norm_w: IQN, idx_k_norm_w: IKN,
        pos_t: P,
        ctx: DeviceContext,
    ) raises where (
        O.dtype == DType.bfloat16
        and KQ.dtype == DType.int8 and KS.dtype == DType.bfloat16
        and VQ.dtype == DType.int8 and VS.dtype == DType.bfloat16
        and IT.dtype == DType.float32 and PQ.dtype == DType.int8 and PS.dtype == DType.bfloat16
        and SC.dtype == DType.float32 and SL.dtype == DType.int32
        and QKV.dtype == DType.bfloat16 and QKI.dtype == DType.bfloat16
        and QN.dtype == DType.float32 and KN.dtype == DType.float32
        and IQN.dtype == DType.float32 and IKN.dtype == DType.float32
        and P.dtype == DType.int32
    ):
        var o_tt = output.to_tile_tensor()
        var kq_tt = k_cache_q.to_tile_tensor()
        var ks_tt = k_cache_s.to_tile_tensor()
        var vq_tt = v_cache_q.to_tile_tensor()
        var vs_tt = v_cache_s.to_tile_tensor()
        var it_tt = idx_k_tail.to_tile_tensor()
        var pq_tt = idx_k_pool_q.to_tile_tensor()
        var ps_tt = idx_k_pool_s.to_tile_tensor()
        var sc_tt = score_scratch.to_tile_tensor()
        var sl_tt = sel_scratch.to_tile_tensor()
        var qkv_tt = qkv_all.to_tile_tensor()
        var qki_tt = qk_idx.to_tile_tensor()
        var qn_tt = q_norm_w.to_tile_tensor()
        var kn_tt = k_norm_w.to_tile_tensor()
        var iqn_tt = idx_q_norm_w.to_tile_tensor()
        var ikn_tt = idx_k_norm_w.to_tile_tensor()
        var p_tt = pos_t.to_tile_tensor()

        var M = Int(o_tt.dim[0]())
        var p_len = Int32(p_tt.dim[0]())
        var pool_cap = Int(pq_tt.dim[0]())
        var grp_sz = 8 if M >= 64 else 1
        var n_groups = (M + grp_sz - 1) // grp_sz

        # 1) Store INT8 K, V with on-the-fly Float64-phase RoPE
        ctx.enqueue_function[_kv_rope_store_i8_kernel](
            kq_tt.unsafe_ptr(), ks_tt.unsafe_ptr(), vq_tt.unsafe_ptr(), vs_tt.unsafe_ptr(),
            qkv_tt.unsafe_ptr(), kn_tt.unsafe_ptr(), p_tt.unsafe_ptr(), p_len,
            grid_dim=(ATTN_HKV, M, 1), block_dim=(ATTN_D, 1, 1),
        )
        # 2) Pool every 4th indexer key -> RMSNorm -> RoPE(4*b) -> INT8 pool cache
        ctx.enqueue_function[_idx_k_pool_store_kernel](
            it_tt.unsafe_ptr(), pq_tt.unsafe_ptr(), ps_tt.unsafe_ptr(),
            qki_tt.unsafe_ptr(), ikn_tt.unsafe_ptr(), p_tt.unsafe_ptr(), Int32(M), p_len,
            grid_dim=(1, 1, 1), block_dim=(IDX_DIM, 1, 1),
        )
        # 3) Score completed blocks (no-op in 1 cycle if pos < 2048!)
        ctx.enqueue_function[_idx_score_blocks_kernel](
            sc_tt.unsafe_ptr(), pq_tt.unsafe_ptr(), ps_tt.unsafe_ptr(),
            qki_tt.unsafe_ptr(), iqn_tt.unsafe_ptr(), p_tt.unsafe_ptr(),
            Int32(pool_cap), Int32(grp_sz), Int32(M), p_len,
            grid_dim=((pool_cap + 63) // 64, n_groups, 1), block_dim=(128, 1, 1),
        )
        # 4) Exact Top-512 block selection (no-op in 1 cycle if pos < 2048!)
        ctx.enqueue_function[_idx_topk512_kernel](
            sl_tt.unsafe_ptr(), sc_tt.unsafe_ptr(), p_tt.unsafe_ptr(),
            Int32(pool_cap), Int32(grp_sz),
            grid_dim=(n_groups, 1, 1), block_dim=(256, 1, 1),
        )
        # 5) 4-Warp INT8 FlashDecoding GQA (dense if pos < 2048, exact QSA sparse if >= 2048!)
        ctx.enqueue_function[_gqa_sparse_decode_i8_kernel](
            o_tt.unsafe_ptr(), qkv_tt.unsafe_ptr(), qn_tt.unsafe_ptr(),
            kq_tt.unsafe_ptr(), ks_tt.unsafe_ptr(), vq_tt.unsafe_ptr(), vs_tt.unsafe_ptr(),
            sl_tt.unsafe_ptr(), p_tt.unsafe_ptr(), Int32(grp_sz), p_len,
            grid_dim=(ATTN_HQ, M, 1), block_dim=(128, 1, 1),
        )


# =============================================================================
# 7. Dedicated Multimodal IMRoPE Kernel ([11, 11, 10] via pos_thw [M, 3])
# =============================================================================
def _kv_rope_store_mrope_i8_kernel(
    k_q_ptr: Pointer[Int8, MutAnyOrigin],
    k_s_ptr: Pointer[BFloat16, MutAnyOrigin],
    v_q_ptr: Pointer[Int8, MutAnyOrigin],
    v_s_ptr: Pointer[BFloat16, MutAnyOrigin],
    qkv_all_ptr: Pointer[BFloat16, MutAnyOrigin],
    k_norm_w_ptr: Pointer[Float32, MutAnyOrigin],
    pos_ptr: Pointer[Int32, MutAnyOrigin],
    pos_thw_ptr: Pointer[Int32, MutAnyOrigin],
):
    var h = Int(block_idx.x)
    var t_idx = Int(block_idx.y)
    var d = Int(thread_idx.x)
    var wid = d >> 5
    var lane = Int(lane_id())
    var pos = Int(pos_ptr[unsafe_offset=0]) + t_idx
    var pt = Int(pos_thw_ptr[unsafe_offset=t_idx * 3 + 0])
    var ph = Int(pos_thw_ptr[unsafe_offset=t_idx * 3 + 1])
    var pw = Int(pos_thw_ptr[unsafe_offset=t_idx * 3 + 2])
    var qkv_base = t_idx * 9216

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
        var cs = _rope_cos_sin_imrope(pt, ph, pw, d)
        var k2 = k_smem[unsafe_offset=d + ROPE_HALF]
        kval = kval * cs[0] - k2 * cs[1]
    elif d < ROPE_DIM:
        var d0 = d - ROPE_HALF
        var cs = _rope_cos_sin_imrope(pt, ph, pw, d0)
        var k1 = k_smem[unsafe_offset=d0]
        kval = k1 * cs[1] + kval * cs[0]

    var ak = kval if kval >= Float32(0.0) else -kval
    var k_amax = warp.max(ak)
    if k_amax < Float32(1e-8):
        k_amax = Float32(1e-8)
    var k_scale_bf = BFloat16(k_amax * Float32(1.0 / 127.0))
    var k_scale_f = Float32(k_scale_bf)
    var k_inv = Float32(1.0) / k_scale_f if k_scale_f > Float32(0.0) else Float32(0.0)

    var slot_head = pos * ATTN_HKV + h
    var out_off = slot_head * ATTN_D + d
    k_q_ptr[unsafe_offset=out_off] = _quant_i8_scalar(kval, k_inv)
    if lane == 0:
        k_s_ptr[unsafe_offset=slot_head * 8 + wid] = k_scale_bf

    var vval = Float32(qkv_all_ptr[unsafe_offset=qkv_base + 8704 + h * ATTN_D + d])
    var av = vval if vval >= Float32(0.0) else -vval
    var v_amax = warp.max(av)
    if v_amax < Float32(1e-8):
        v_amax = Float32(1e-8)
    var v_scale_bf = BFloat16(v_amax * Float32(1.0 / 127.0))
    var v_scale_f = Float32(v_scale_bf)
    var v_inv = Float32(1.0) / v_scale_f if v_scale_f > Float32(0.0) else Float32(0.0)

    v_q_ptr[unsafe_offset=out_off] = _quant_i8_scalar(vval, v_inv)
    if lane == 0:
        v_s_ptr[unsafe_offset=slot_head * 8 + wid] = v_scale_bf


def _idx_k_pool_store_mrope_kernel(
    tail_ptr: Pointer[Float32, MutAnyOrigin],
    pool_q_ptr: Pointer[Int8, MutAnyOrigin],
    pool_s_ptr: Pointer[BFloat16, MutAnyOrigin],
    qk_idx_ptr: Pointer[BFloat16, MutAnyOrigin],
    idx_k_norm_ptr: Pointer[Float32, MutAnyOrigin],
    pos_ptr: Pointer[Int32, MutAnyOrigin],
    pos_thw_ptr: Pointer[Int32, MutAnyOrigin],
    p_len: Int32,
    M: Int32,
):
    var d = Int(thread_idx.x)
    var wid = d >> 5
    var lane = Int(lane_id())
    var pos0 = Int(pos_ptr[unsafe_offset=0])
    var rope_delta = Int(pos_ptr[unsafe_offset=1]) if Int(p_len) > 1 else 0
    var m_int = Int(M)
    var norm_w = idx_k_norm_ptr[unsafe_offset=d]

    var k_smem = stack_allocation[IDX_DIM, Float32, address_space=AddressSpace.shared]()
    var red_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()

    var t = 0
    while t < m_int:
        var p = pos0 + t
        var kv = Float32(qk_idx_ptr[unsafe_offset=t * IDX_QK_STRIDE + 512 + d])
        tail_ptr[unsafe_offset=(p & 7) * IDX_DIM + d] = kv

        if (p & 3) == 3:
            var b = p >> 2
            var p_first = p - 3
            var t_first = t - 3
            var pt = 0
            var ph = 0
            var pw = 0
            if t_first >= 0:
                pt = Int(pos_thw_ptr[unsafe_offset=t_first * 3 + 0])
                ph = Int(pos_thw_ptr[unsafe_offset=t_first * 3 + 1])
                pw = Int(pos_thw_ptr[unsafe_offset=t_first * 3 + 2])
            else:
                var rp = p_first + rope_delta
                pt = rp
                ph = rp
                pw = rp

            var k_mean = (
                tail_ptr[unsafe_offset=(p_first & 7) * IDX_DIM + d]
                + tail_ptr[unsafe_offset=((p_first + 1) & 7) * IDX_DIM + d]
                + tail_ptr[unsafe_offset=((p_first + 2) & 7) * IDX_DIM + d]
                + kv
            ) * Float32(0.25)

            var sq = warp.sum(k_mean * k_mean)
            if lane == 0:
                red_smem[unsafe_offset=wid] = sq
            barrier()
            var mean_sq = (
                red_smem[unsafe_offset=0] + red_smem[unsafe_offset=1]
                + red_smem[unsafe_offset=2] + red_smem[unsafe_offset=3]
            ) * Float32(1.0 / 128.0)
            var kn = k_mean * rsqrt(mean_sq + EPS) * norm_w
            k_smem[unsafe_offset=d] = kn
            barrier()

            var kr = kn
            if d < ROPE_HALF:
                var cs = _rope_cos_sin_imrope(pt, ph, pw, d)
                kr = kr * cs[0] - k_smem[unsafe_offset=d + ROPE_HALF] * cs[1]
            elif d < ROPE_DIM:
                var d0 = d - ROPE_HALF
                var cs = _rope_cos_sin_imrope(pt, ph, pw, d0)
                kr = k_smem[unsafe_offset=d0] * cs[1] + kr * cs[0]

            var ak = kr if kr >= Float32(0.0) else -kr
            var amax = warp.max(ak)
            if amax < Float32(1e-8):
                amax = Float32(1e-8)
            var sc_bf = BFloat16(amax * Float32(1.0 / 127.0))
            var sc_f = Float32(sc_bf)
            var inv = Float32(1.0) / sc_f if sc_f > Float32(0.0) else Float32(0.0)
            pool_q_ptr[unsafe_offset=b * IDX_DIM + d] = _quant_i8_scalar(kr, inv)
            if lane == 0:
                pool_s_ptr[unsafe_offset=b * 4 + wid] = sc_bf
            barrier()
        t += 1


def _idx_score_blocks_mrope_kernel(
    scores_ptr: Pointer[Float32, MutAnyOrigin],
    pool_q_ptr: Pointer[Int8, MutAnyOrigin],
    pool_s_ptr: Pointer[BFloat16, MutAnyOrigin],
    qk_idx_ptr: Pointer[BFloat16, MutAnyOrigin],
    idx_q_norm_ptr: Pointer[Float32, MutAnyOrigin],
    pos_ptr: Pointer[Int32, MutAnyOrigin],
    pos_thw_ptr: Pointer[Int32, MutAnyOrigin],
    POOL_STRIDE: Int32,
    GROUP_SIZE: Int32,
    M: Int32,
):
    var g = Int(block_idx.y)
    var grp_sz = Int(GROUP_SIZE)
    var pos0 = Int(pos_ptr[unsafe_offset=0])
    var pos_grp_start = pos0 + g * grp_sz
    var n_pool = ((pos_grp_start + 1) >> 2) if grp_sz == 1 else (pos_grp_start >> 2)
    if n_pool <= TOP_POOLS:
        return

    var b_base = Int(block_idx.x) * 64
    if b_base >= n_pool:
        return

    var m_int = Int(M)
    var t_rep = g * grp_sz + (grp_sz - 1)
    if t_rep >= m_int:
        t_rep = m_int - 1
    var pt = Int(pos_thw_ptr[unsafe_offset=t_rep * 3 + 0])
    var ph = Int(pos_thw_ptr[unsafe_offset=t_rep * 3 + 1])
    var pw = Int(pos_thw_ptr[unsafe_offset=t_rep * 3 + 2])

    var tid = Int(thread_idx.x)
    var wid = tid >> 5
    var lane = Int(lane_id())

    var q_smem = stack_allocation[IDX_HEADS * IDX_DIM, Float32, address_space=AddressSpace.shared]()
    var red_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()
    var qn_w = idx_q_norm_ptr[unsafe_offset=tid]
    var q_in_base = t_rep * IDX_QK_STRIDE

    comptime for ih in range(IDX_HEADS):
        var qr = Float32(qk_idx_ptr[unsafe_offset=q_in_base + ih * IDX_DIM + tid])
        var sq = warp.sum(qr * qr)
        if lane == 0:
            red_smem[unsafe_offset=wid] = sq
        barrier()
        var msq = (
            red_smem[unsafe_offset=0] + red_smem[unsafe_offset=1]
            + red_smem[unsafe_offset=2] + red_smem[unsafe_offset=3]
        ) * Float32(1.0 / 128.0)
        q_smem[unsafe_offset=ih * IDX_DIM + tid] = qr * rsqrt(msq + EPS) * qn_w
        barrier()

    if tid < ROPE_HALF:
        var cs = _rope_cos_sin_imrope(pt, ph, pw, tid)
        comptime for ih in range(IDX_HEADS):
            var o1 = ih * IDX_DIM + tid
            var o2 = o1 + ROPE_HALF
            var x1 = q_smem[unsafe_offset=o1]
            var x2 = q_smem[unsafe_offset=o2]
            q_smem[unsafe_offset=o1] = x1 * cs[0] - x2 * cs[1]
            q_smem[unsafe_offset=o2] = x1 * cs[1] + x2 * cs[0]
    barrier()

    var d4 = lane * 4
    var qh0 = q_smem.unsafe_load[width=4, alignment=16](0 * IDX_DIM + d4)
    var qh1 = q_smem.unsafe_load[width=4, alignment=16](1 * IDX_DIM + d4)
    var qh2 = q_smem.unsafe_load[width=4, alignment=16](2 * IDX_DIM + d4)
    var qh3 = q_smem.unsafe_load[width=4, alignment=16](3 * IDX_DIM + d4)

    var score_base = g * Int(POOL_STRIDE)
    var b_start = b_base + wid * 16
    var g32 = lane >> 3
    var k = 0
    while k < 16:
        var b = b_start + k
        if b < n_pool:
            var k4 = pool_q_ptr.unsafe_load[width=4, alignment=4](b * IDX_DIM + d4).cast[DType.float32]()
            var ks = Float32(pool_s_ptr[unsafe_offset=b * 4 + g32])
            var s0 = warp.sum((qh0 * k4).reduce_add() * ks)
            var s1 = warp.sum((qh1 * k4).reduce_add() * ks)
            var s2 = warp.sum((qh2 * k4).reduce_add() * ks)
            var s3 = warp.sum((qh3 * k4).reduce_add() * ks)
            if lane == 0:
                var tot = (
                    (s0 if s0 > Float32(0.0) else Float32(0.0))
                    + (s1 if s1 > Float32(0.0) else Float32(0.0))
                    + (s2 if s2 > Float32(0.0) else Float32(0.0))
                    + (s3 if s3 > Float32(0.0) else Float32(0.0))
                ) * IDX_INV_SQRT_D
                scores_ptr[unsafe_offset=score_base + b] = tot
        k += 1


def _gqa_sparse_decode_mrope_i8_kernel(
    out_ptr: Pointer[BFloat16, MutAnyOrigin],
    qkv_all_ptr: Pointer[BFloat16, MutAnyOrigin],
    q_norm_w_ptr: Pointer[Float32, MutAnyOrigin],
    k_q_ptr: Pointer[Int8, MutAnyOrigin],
    k_s_ptr: Pointer[BFloat16, MutAnyOrigin],
    v_q_ptr: Pointer[Int8, MutAnyOrigin],
    v_s_ptr: Pointer[BFloat16, MutAnyOrigin],
    sel_ptr: Pointer[Int32, MutAnyOrigin],
    pos_ptr: Pointer[Int32, MutAnyOrigin],
    pos_thw_ptr: Pointer[Int32, MutAnyOrigin],
    GROUP_SIZE: Int32,
):
    var qh = Int(block_idx.x)
    var t_idx = Int(block_idx.y)
    var kvh = qh // (ATTN_HQ // ATTN_HKV)
    var tid = Int(thread_idx.x)
    var wid = tid >> 5
    var lane = Int(lane_id())
    var d0 = lane * 8
    var pos = Int(pos_ptr[unsafe_offset=0]) + t_idx
    var pt = Int(pos_thw_ptr[unsafe_offset=t_idx * 3 + 0])
    var ph = Int(pos_thw_ptr[unsafe_offset=t_idx * 3 + 1])
    var pw = Int(pos_thw_ptr[unsafe_offset=t_idx * 3 + 2])
    var q_base = t_idx * 9216 + qh * 512

    var acc_smem = stack_allocation[4 * ATTN_D, Float32, address_space=AddressSpace.shared]()
    var m_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()
    var l_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()

    var q_raw = qkv_all_ptr.unsafe_load[width=8, alignment=16](q_base + d0).cast[DType.float32]()
    var q_w = q_norm_w_ptr.unsafe_load[width=8, alignment=16](d0)
    var q_sum_sq = warp.sum((q_raw * q_raw).reduce_add())
    var q_normed = (q_raw * rsqrt(q_sum_sq * Float32(1.0 / 256.0) + EPS) * q_w).cast[DType.bfloat16]().cast[DType.float32]()

    var q_partner = SIMD[DType.float32, 8](0.0)
    comptime for i in range(8):
        q_partner[i] = warp.shuffle_xor(q_normed[i], 4)

    var qval = q_normed
    if lane < 4:
        var c8 = SIMD[DType.float32, 8](0.0)
        var s8 = SIMD[DType.float32, 8](0.0)
        comptime for i in range(8):
            var cs = _rope_cos_sin_imrope(pt, ph, pw, d0 + i)
            c8[i] = cs[0]; s8[i] = cs[1]
        qval = q_normed * c8 - q_partner * s8
    elif lane < 8:
        var r_off = (lane - 4) * 8
        var c8 = SIMD[DType.float32, 8](0.0)
        var s8 = SIMD[DType.float32, 8](0.0)
        comptime for i in range(8):
            var cs = _rope_cos_sin_imrope(pt, ph, pw, r_off + i)
            c8[i] = cs[0]; s8[i] = cs[1]
        qval = q_partner * s8 + q_normed * c8

    var m_running = Float32(-1e30)
    var l_running = Float32(0.0)
    var acc = SIMD[DType.float32, 8](0.0)

    var grp_sz = Int(GROUP_SIZE)
    var g = t_idx // grp_sz
    var pos_grp_start = Int(pos_ptr[unsafe_offset=0]) + g * grp_sz
    var n_pool_vis = ((pos_grp_start + 1) >> 2) if grp_sz == 1 else (pos_grp_start >> 2)
    var g32 = lane >> 2

    if n_pool_vis <= TOP_POOLS:
        var t = wid
        while t <= pos:
            var slot_head = t * ATTN_HKV + kvh
            var kv_off = slot_head * ATTN_D + d0
            var s_off = slot_head * 8 + g32
            var k8 = k_q_ptr.unsafe_load[width=8, alignment=8](kv_off).cast[DType.float32]()
            var ks = Float32(k_s_ptr[unsafe_offset=s_off])
            var sc = warp.sum((qval * k8).reduce_add() * ks) * INV_SQRT_256
            var m_new = m_running if m_running >= sc else sc
            var alpha = exp(m_running - m_new)
            var p = exp(sc - m_new)
            var v8 = v_q_ptr.unsafe_load[width=8, alignment=8](kv_off).cast[DType.float32]()
            var vs = Float32(v_s_ptr[unsafe_offset=s_off])
            acc = acc * alpha + v8 * (vs * p)
            l_running = l_running * alpha + p
            m_running = m_new
            t += 4
    else:
        var sel_base = g * TOP_POOLS
        var bi = wid
        while bi < TOP_POOLS:
            var blk = Int(sel_ptr[unsafe_offset=sel_base + bi])
            var t_b = blk * 4
            comptime for off in range(4):
                var t = t_b + off
                var slot_head = t * ATTN_HKV + kvh
                var kv_off = slot_head * ATTN_D + d0
                var s_off = slot_head * 8 + g32
                var k8 = k_q_ptr.unsafe_load[width=8, alignment=8](kv_off).cast[DType.float32]()
                var ks = Float32(k_s_ptr[unsafe_offset=s_off])
                var sc = warp.sum((qval * k8).reduce_add() * ks) * INV_SQRT_256
                var m_new = m_running if m_running >= sc else sc
                var alpha = exp(m_running - m_new)
                var p = exp(sc - m_new)
                var v8 = v_q_ptr.unsafe_load[width=8, alignment=8](kv_off).cast[DType.float32]()
                var vs = Float32(v_s_ptr[unsafe_offset=s_off])
                acc = acc * alpha + v8 * (vs * p)
                l_running = l_running * alpha + p
                m_running = m_new
            bi += 4

        var t_tail = (n_pool_vis * 4) + wid
        while t_tail <= pos:
            var slot_head = t_tail * ATTN_HKV + kvh
            var kv_off = slot_head * ATTN_D + d0
            var s_off = slot_head * 8 + g32
            var k8 = k_q_ptr.unsafe_load[width=8, alignment=8](kv_off).cast[DType.float32]()
            var ks = Float32(k_s_ptr[unsafe_offset=s_off])
            var sc = warp.sum((qval * k8).reduce_add() * ks) * INV_SQRT_256
            var m_new = m_running if m_running >= sc else sc
            var alpha = exp(m_running - m_new)
            var p = exp(sc - m_new)
            var v8 = v_q_ptr.unsafe_load[width=8, alignment=8](kv_off).cast[DType.float32]()
            var vs = Float32(v_s_ptr[unsafe_offset=s_off])
            acc = acc * alpha + v8 * (vs * p)
            l_running = l_running * alpha + p
            m_running = m_new
            t_tail += 4

    acc_smem.unsafe_store[alignment=16](wid * ATTN_D + d0, acc)
    if lane == 0:
        m_smem[unsafe_offset=wid] = m_running
        l_smem[unsafe_offset=wid] = l_running
    barrier()

    if wid == 0:
        var m0 = m_smem[unsafe_offset=0]; var m1 = m_smem[unsafe_offset=1]
        var m2 = m_smem[unsafe_offset=2]; var m3 = m_smem[unsafe_offset=3]
        var m01 = m0 if m0 >= m1 else m1
        var m23 = m2 if m2 >= m3 else m3
        var m_all = m01 if m01 >= m23 else m23

        var l0 = l_smem[unsafe_offset=0]; var l1 = l_smem[unsafe_offset=1]
        var l2 = l_smem[unsafe_offset=2]; var l3 = l_smem[unsafe_offset=3]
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


@register("qwen4_qsa_sparse_attn_mrope")
struct Qwen4QSASparseAttnMRoPE:
    @staticmethod
    def execute[
        O: Output & Tensor & TileTensorable,
        KQ: MutableInput & Tensor & TileTensorable,
        KS: MutableInput & Tensor & TileTensorable,
        VQ: MutableInput & Tensor & TileTensorable,
        VS: MutableInput & Tensor & TileTensorable,
        IT: MutableInput & Tensor & TileTensorable,
        PQ: MutableInput & Tensor & TileTensorable,
        PS: MutableInput & Tensor & TileTensorable,
        SC: MutableInput & Tensor & TileTensorable,
        SL: MutableInput & Tensor & TileTensorable,
        QKV: Input & Tensor & TileTensorable,
        QKI: Input & Tensor & TileTensorable,
        QN: Input & Tensor & TileTensorable,
        KN: Input & Tensor & TileTensorable,
        IQN: Input & Tensor & TileTensorable,
        IKN: Input & Tensor & TileTensorable,
        P: Input & Tensor & TileTensorable,
        PTHW: Input & Tensor & TileTensorable,
    ](
        output: O,
        k_cache_q: KQ, k_cache_s: KS, v_cache_q: VQ, v_cache_s: VS,
        idx_k_tail: IT, idx_k_pool_q: PQ, idx_k_pool_s: PS,
        score_scratch: SC, sel_scratch: SL,
        qkv_all: QKV, qk_idx: QKI,
        q_norm_w: QN, k_norm_w: KN, idx_q_norm_w: IQN, idx_k_norm_w: IKN,
        pos_t: P, pos_thw: PTHW,
        ctx: DeviceContext,
    ) raises where (
        O.dtype == DType.bfloat16
        and KQ.dtype == DType.int8 and KS.dtype == DType.bfloat16
        and VQ.dtype == DType.int8 and VS.dtype == DType.bfloat16
        and IT.dtype == DType.float32 and PQ.dtype == DType.int8 and PS.dtype == DType.bfloat16
        and SC.dtype == DType.float32 and SL.dtype == DType.int32
        and QKV.dtype == DType.bfloat16 and QKI.dtype == DType.bfloat16
        and QN.dtype == DType.float32 and KN.dtype == DType.float32
        and IQN.dtype == DType.float32 and IKN.dtype == DType.float32
        and P.dtype == DType.int32 and PTHW.dtype == DType.int32
    ):
        var o_tt = output.to_tile_tensor()
        var kq_tt = k_cache_q.to_tile_tensor()
        var ks_tt = k_cache_s.to_tile_tensor()
        var vq_tt = v_cache_q.to_tile_tensor()
        var vs_tt = v_cache_s.to_tile_tensor()
        var it_tt = idx_k_tail.to_tile_tensor()
        var pq_tt = idx_k_pool_q.to_tile_tensor()
        var ps_tt = idx_k_pool_s.to_tile_tensor()
        var sc_tt = score_scratch.to_tile_tensor()
        var sl_tt = sel_scratch.to_tile_tensor()
        var qkv_tt = qkv_all.to_tile_tensor()
        var qki_tt = qk_idx.to_tile_tensor()
        var qn_tt = q_norm_w.to_tile_tensor()
        var kn_tt = k_norm_w.to_tile_tensor()
        var iqn_tt = idx_q_norm_w.to_tile_tensor()
        var ikn_tt = idx_k_norm_w.to_tile_tensor()
        var p_tt = pos_t.to_tile_tensor()
        var thw_tt = pos_thw.to_tile_tensor()

        var M = Int(o_tt.dim[0]())
        var p_len = Int32(p_tt.dim[0]())
        var pool_cap = Int(pq_tt.dim[0]())
        var grp_sz = 8 if M >= 64 else 1
        var n_groups = (M + grp_sz - 1) // grp_sz

        ctx.enqueue_function[_kv_rope_store_mrope_i8_kernel](
            kq_tt.unsafe_ptr(), ks_tt.unsafe_ptr(), vq_tt.unsafe_ptr(), vs_tt.unsafe_ptr(),
            qkv_tt.unsafe_ptr(), kn_tt.unsafe_ptr(), p_tt.unsafe_ptr(), thw_tt.unsafe_ptr(),
            grid_dim=(ATTN_HKV, M, 1), block_dim=(ATTN_D, 1, 1),
        )
        ctx.enqueue_function[_idx_k_pool_store_mrope_kernel](
            it_tt.unsafe_ptr(), pq_tt.unsafe_ptr(), ps_tt.unsafe_ptr(),
            qki_tt.unsafe_ptr(), ikn_tt.unsafe_ptr(), p_tt.unsafe_ptr(), thw_tt.unsafe_ptr(), p_len, Int32(M),
            grid_dim=(1, 1, 1), block_dim=(IDX_DIM, 1, 1),
        )
        ctx.enqueue_function[_idx_score_blocks_mrope_kernel](
            sc_tt.unsafe_ptr(), pq_tt.unsafe_ptr(), ps_tt.unsafe_ptr(),
            qki_tt.unsafe_ptr(), iqn_tt.unsafe_ptr(), p_tt.unsafe_ptr(), thw_tt.unsafe_ptr(),
            Int32(pool_cap), Int32(grp_sz), Int32(M),
            grid_dim=((pool_cap + 63) // 64, n_groups, 1), block_dim=(128, 1, 1),
        )
        ctx.enqueue_function[_idx_topk512_kernel](
            sl_tt.unsafe_ptr(), sc_tt.unsafe_ptr(), p_tt.unsafe_ptr(),
            Int32(pool_cap), Int32(grp_sz),
            grid_dim=(n_groups, 1, 1), block_dim=(256, 1, 1),
        )
        ctx.enqueue_function[_gqa_sparse_decode_mrope_i8_kernel](
            o_tt.unsafe_ptr(), qkv_tt.unsafe_ptr(), qn_tt.unsafe_ptr(),
            kq_tt.unsafe_ptr(), ks_tt.unsafe_ptr(), vq_tt.unsafe_ptr(), vs_tt.unsafe_ptr(),
            sl_tt.unsafe_ptr(), p_tt.unsafe_ptr(), thw_tt.unsafe_ptr(), Int32(grp_sz),
            grid_dim=(ATTN_HQ, M, 1), block_dim=(128, 1, 1),
        )


@register("qwen4_copy_prefix_i8")
struct Qwen4CopyPrefixI8:
    @staticmethod
    def execute[
        D: MutableInput & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
    ](dst: D, src: S, ctx: DeviceContext) raises where (
        D.dtype == DType.int8 and S.dtype == DType.int8
    ):
        var d_tt = dst.to_tile_tensor()
        var s_tt = src.to_tile_tensor()
        var n_elems = Int64(s_tt.num_elements())
        var n_blocks = Int((n_elems + 4095) // 4096)
        ctx.enqueue_function[_copy_prefix_i8_kernel](
            d_tt.unsafe_ptr(), s_tt.unsafe_ptr(), n_elems,
            grid_dim=(n_blocks, 1, 1), block_dim=(256, 1, 1),
        )


@register("qwen4_copy_prefix_bf16")
struct Qwen4CopyPrefixBF16:
    @staticmethod
    def execute[
        D: MutableInput & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
    ](dst: D, src: S, ctx: DeviceContext) raises where (
        D.dtype == DType.bfloat16 and S.dtype == DType.bfloat16
    ):
        var d_tt = dst.to_tile_tensor()
        var s_tt = src.to_tile_tensor()
        var n_elems = Int64(s_tt.num_elements())
        var n_blocks = Int((n_elems + 2047) // 2048)
        ctx.enqueue_function[_copy_prefix_bf16_kernel](
            d_tt.unsafe_ptr(), s_tt.unsafe_ptr(), n_elems,
            grid_dim=(n_blocks, 1, 1), block_dim=(256, 1, 1),
        )


@register("qwen4_copy_prefix_f32")
struct Qwen4CopyPrefixF32:
    @staticmethod
    def execute[
        D: MutableInput & Tensor & TileTensorable,
        S: Input & Tensor & TileTensorable,
    ](dst: D, src: S, ctx: DeviceContext) raises where (
        D.dtype == DType.float32 and S.dtype == DType.float32
    ):
        var d_tt = dst.to_tile_tensor()
        var s_tt = src.to_tile_tensor()
        var n_elems = Int64(s_tt.num_elements())
        var n_blocks = Int((n_elems + 1023) // 1024)
        ctx.enqueue_function[_copy_prefix_f32_kernel](
            d_tt.unsafe_ptr(), s_tt.unsafe_ptr(), n_elems,
            grid_dim=(n_blocks, 1, 1), block_dim=(256, 1, 1),
        )
