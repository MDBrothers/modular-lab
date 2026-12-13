"""Stage 7 Chunkwise Parallel WY-Representation GatedDeltaNet Prefill (RDNA 3.5 WMMA).

Implements exact 32-token chunkwise WY GatedDeltaNet recurrence using native
`v_wmma_f32_16x16x16_bf16` matrix cores on `gfx1151`:
  - Updates the 2 MB `ssm_state` ONCE per 32 tokens instead of once per token (32x less L2 traffic!)
  - Computes K@K^T, Q@K^T, W@S, Q@S, and K_g^T@Delta with native 16x16x16 BF16->F32 WMMA!
  - Automatically falls back to `_gdn_recur_chunk_kernel` on non-AMD GPUs (sm_89) or M % 32 != 0.
"""

from extensibility import Input, MutableInput, Output, Tensor, TileTensorable, register
from max.gpu import barrier, block_idx, lane_id, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from std.math import exp, log, rsqrt
from std.memory import Pointer, bitcast, stack_allocation
from std.sys import is_amd_gpu
from std.sys.intrinsics import llvm_intrinsic

from .prefill_wmma import _gdn_conv_chunk_kernel, _gdn_recur_chunk_kernel


comptime D_HEAD = 128
comptime H_K = 16
comptime H_V = 32
comptime CONV_C = 8192
comptime Z_DIM = 4096
comptime CHUNK = 32
comptime INV_SQRT_D = Float32(0.08838834764831845)
comptime EPS = Float32(1e-6)


@always_inline
def _wmma_bf16_16x16x16(
    a: SIMD[DType.bfloat16, 16],
    b: SIMD[DType.bfloat16, 16],
    c: SIMD[DType.float32, 8],
) -> SIMD[DType.float32, 8]:
    """Native RDNA 3.5 v_wmma_f32_16x16x16_bf16: D[16,16] = A[16,16] @ B[16,16]^T + C[16,16]."""
    comptime if is_amd_gpu():
        return llvm_intrinsic[
            "llvm.amdgcn.wmma.f32.16x16x16.bf16",
            SIMD[DType.float32, 8],
            has_side_effect=False,
        ](bitcast[DType.int16, 16](a), bitcast[DType.int16, 16](b), c)
    else:
        return c


def _gdn_wy_chunk32_wmma_kernel(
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
    """Exact 32-token chunkwise WY GatedDeltaNet using RDNA 3.5 WMMA (Grid=32, Block=128).
    LDS budget: 59.8 KB (<= 64 KB RDNA 3.5 LDS; guarded with `comptime if is_amd_gpu()` so
    NVIDIA sm_89's 48 KB static smem limit is never triggered during cross-GPU builds).
    """
    comptime if not is_amd_gpu():
        return
    var h = Int(block_idx.x)
    var tid = Int(thread_idx.x)   # 0..127
    var wid = tid >> 5            # 0..3 (4 warps)
    var lane = Int(lane_id())     # 0..31
    var l16 = lane & 15           # 0..15 (WMMA row/col index)
    var half = lane >> 4          # 0..1  (WMMA even/odd row half)
    var hk = h % H_K

    var q_smem = stack_allocation[CHUNK * D_HEAD, BFloat16, address_space=AddressSpace.shared]()   # 8 KB
    var k_smem = stack_allocation[CHUNK * D_HEAD, BFloat16, address_space=AddressSpace.shared]()   # 8 KB
    var u_smem = stack_allocation[CHUNK * D_HEAD, Float32, address_space=AddressSpace.shared]()    # 16 KB
    var w_smem = stack_allocation[CHUNK * D_HEAD, BFloat16, address_space=AddressSpace.shared]()   # 8 KB
    var qs_smem = stack_allocation[CHUNK * D_HEAD, BFloat16, address_space=AddressSpace.shared]()  # 8 KB
    var mat_smem = stack_allocation[CHUNK * CHUNK, Float32, address_space=AddressSpace.shared]()   # 4 KB
    var p_smem = stack_allocation[CHUNK * CHUNK, Float32, address_space=AddressSpace.shared]()     # 4 KB
    var st_ptr = stack_allocation[64 * 16, BFloat16, address_space=AddressSpace.shared]()          # 2 KB
    var gamma_smem = stack_allocation[CHUNK, Float32, address_space=AddressSpace.shared]()
    var beta_smem = stack_allocation[CHUNK, Float32, address_space=AddressSpace.shared]()
    var row_m_smem = stack_allocation[CHUNK, Float32, address_space=AddressSpace.shared]()
    var red_smem = stack_allocation[4, Float32, address_space=AddressSpace.shared]()

    var s_head_base = h * (D_HEAD * D_HEAD)
    var ssm_a_h = ssm_a_ptr[unsafe_offset=h]
    var ssm_dt_h = ssm_dt_ptr[unsafe_offset=h]
    var ssm_norm_tid = ssm_norm_ptr[unsafe_offset=tid]
    var n_chunks = Int(M) // CHUNK

    var ch = 0
    while ch < n_chunks:
        var t_base = ch * CHUNK

        # ---------------------------------------------------------------------
        # Phase 1: beta[0..31], cumulative gamma[0..31], and L2-normalized Q, K, beta*V
        # ---------------------------------------------------------------------
        if tid < CHUNK:
            var ba_off = (t_base + tid) * 64
            var beta_raw = Float32(ba_ptr[unsafe_offset=ba_off + h])
            var alpha_raw = Float32(ba_ptr[unsafe_offset=ba_off + 32 + h])
            beta_smem[unsafe_offset=tid] = Float32(1.0) / (Float32(1.0) + exp(-beta_raw))
            var ab = alpha_raw + ssm_dt_h
            var abs_ab = ab if ab >= Float32(0.0) else -ab
            var max_ab = ab if ab >= Float32(0.0) else Float32(0.0)
            var softplus = max_ab + log(Float32(1.0) + exp(-abs_ab))
            gamma_smem[unsafe_offset=tid] = softplus * ssm_a_h
        barrier()

        if tid == 0:
            var run = Float32(0.0)
            for r in range(CHUNK):
                run += gamma_smem[unsafe_offset=r]
                gamma_smem[unsafe_offset=r] = run
        barrier()

        # Each warp normalizes 8 rows (t = wid, wid+4, ..., wid+28); 32 lanes x 4 dims = 128
        var d4 = lane * 4
        var row_i = 0
        while row_i < 8:
            var t = wid + row_i * 4
            var c_off = (t_base + t) * CONV_C
            var q4 = conv_out_ptr.unsafe_load[width=4, alignment=16](c_off + hk * D_HEAD + d4)
            var k4 = conv_out_ptr.unsafe_load[width=4, alignment=16](c_off + 2048 + hk * D_HEAD + d4)
            var v4 = conv_out_ptr.unsafe_load[width=4, alignment=16](c_off + 4096 + h * D_HEAD + d4)

            var q_inv = rsqrt(warp.sum((q4 * q4).reduce_add()) + EPS)
            var k_inv = rsqrt(warp.sum((k4 * k4).reduce_add()) + EPS)
            var b_t = beta_smem[unsafe_offset=t]

            q_smem.unsafe_store[alignment=8](t * D_HEAD + d4, (q4 * q_inv).cast[DType.bfloat16]())
            k_smem.unsafe_store[alignment=8](t * D_HEAD + d4, (k4 * k_inv).cast[DType.bfloat16]())
            u_smem.unsafe_store[alignment=16](t * D_HEAD + d4, v4 * b_t)
            row_i += 1
        barrier()

        # ---------------------------------------------------------------------
        # Phase 2: Build M = tril(beta * exp(G_r - G_c) * (K @ K^T), -1)
        #          and   P = tril(exp(G_r - G_c) * (Q @ K^T), 0) via WMMA!
        # ---------------------------------------------------------------------
        var tr = (wid >> 1) * 16
        var tc = (wid & 1) * 16
        var kk_acc = SIMD[DType.float32, 8](0.0)
        var qk_acc = SIMD[DType.float32, 8](0.0)
        comptime for kt in range(8):
            var a_k = k_smem.unsafe_load[width=16, alignment=16]((tr + l16) * D_HEAD + kt * 16)
            var a_q = q_smem.unsafe_load[width=16, alignment=16]((tr + l16) * D_HEAD + kt * 16)
            var b_k = k_smem.unsafe_load[width=16, alignment=16]((tc + l16) * D_HEAD + kt * 16)
            kk_acc = _wmma_bf16_16x16x16(a_k, b_k, kk_acc)
            qk_acc = _wmma_bf16_16x16x16(a_q, b_k, qk_acc)

        var c_idx = tc + l16
        var gc = gamma_smem[unsafe_offset=c_idx]
        comptime for r in range(8):
            var r_idx = tr + r * 2 + half
            var gr = gamma_smem[unsafe_offset=r_idx]
            var decay = exp(gr - gc) if r_idx >= c_idx else Float32(0.0)
            p_smem[unsafe_offset=r_idx * CHUNK + c_idx] = qk_acc[r] * decay
            var m_val = (kk_acc[r] * decay * beta_smem[unsafe_offset=r_idx]) if r_idx > c_idx else Float32(0.0)
            mat_smem[unsafe_offset=r_idx * CHUNK + c_idx] = m_val
        barrier()

        # ---------------------------------------------------------------------
        # Phase 3: Invert 32x32 unit lower-triangular (I + M) -> A in mat_smem
        # ---------------------------------------------------------------------
        if wid == 0:
            var c = lane
            mat_smem[unsafe_offset=c * CHUNK + c] = Float32(1.0)
            for r in range(1, CHUNK):
                row_m_smem[unsafe_offset=c] = mat_smem[unsafe_offset=r * CHUNK + c]
                if c < r:
                    var s = -row_m_smem[unsafe_offset=c]
                    for k in range(c + 1, r):
                        s -= row_m_smem[unsafe_offset=k] * mat_smem[unsafe_offset=k * CHUNK + c]
                    mat_smem[unsafe_offset=r * CHUNK + c] = s
        barrier()

        # ---------------------------------------------------------------------
        # Phase 4: In-place U = A @ (beta*V) (reverse r=31..0!) and W = A @ (beta*exp(G)*K)
        # ---------------------------------------------------------------------
        # 128 threads = 1 thread per feature dimension d = tid (0..127)
        var r_rev = CHUNK - 1
        while r_rev >= 0:
            var u_sum = u_smem[unsafe_offset=r_rev * D_HEAD + tid]  # A[r, r] == 1
            var k_r = Float32(k_smem[unsafe_offset=r_rev * D_HEAD + tid]) * beta_smem[unsafe_offset=r_rev] * exp(gamma_smem[unsafe_offset=r_rev])
            var w_sum = k_r
            var a_row_off = r_rev * CHUNK
            var k_i = 0
            while k_i < r_rev:
                var a_rk = mat_smem[unsafe_offset=a_row_off + k_i]
                u_sum += a_rk * u_smem[unsafe_offset=k_i * D_HEAD + tid]
                var k_ki = Float32(k_smem[unsafe_offset=k_i * D_HEAD + tid]) * beta_smem[unsafe_offset=k_i] * exp(gamma_smem[unsafe_offset=k_i])
                w_sum += a_rk * k_ki
                k_i += 1
            u_smem[unsafe_offset=r_rev * D_HEAD + tid] = u_sum
            w_smem[unsafe_offset=r_rev * D_HEAD + tid] = BFloat16(w_sum)
            r_rev -= 1
        barrier()

        # ---------------------------------------------------------------------
        # Phase 5: Delta = U - W @ S_{-1} and QS = exp(G) * (Q @ S_{-1}) via WMMA!
        #          Reads 64 KB ssm_state ONCE per head (2 passes of 64 j-cols)!
        #          Reuses mat_smem (4 KB = 2048 BF16) as transposed S_tile[64 j, 16 i]!
        # ---------------------------------------------------------------------
        comptime for j_pass in range(2):
            var j_base = j_pass * 64
            var ws0 = SIMD[DType.float32, 8](0.0)
            var ws1 = SIMD[DType.float32, 8](0.0)
            var qs0 = SIMD[DType.float32, 8](0.0)
            var qs1 = SIMD[DType.float32, 8](0.0)

            var it = 0
            while it < 8:
                # Cooperatively load S[it*16..+15, j_base..+63] (16x64 = 1024 floats = 8/thread)
                # Store transposed into st_ptr[j_loc * 16 + i_loc] (BF16)
                var j_loc_c = tid & 63
                var i_half = tid >> 6  # 0 or 1
                comptime for ir in range(8):
                    var i_loc = i_half * 8 + ir
                    var sv = ssm_st_ptr[unsafe_offset=s_head_base + (it * 16 + i_loc) * D_HEAD + j_base + j_loc_c]
                    st_ptr[unsafe_offset=j_loc_c * 16 + i_loc] = BFloat16(sv)
                barrier()

                var b_s = st_ptr.unsafe_load[width=16, alignment=16]((wid * 16 + l16) * 16)
                var aw0 = w_smem.unsafe_load[width=16, alignment=16](l16 * D_HEAD + it * 16)
                var aw1 = w_smem.unsafe_load[width=16, alignment=16]((16 + l16) * D_HEAD + it * 16)
                var aq0 = q_smem.unsafe_load[width=16, alignment=16](l16 * D_HEAD + it * 16)
                var aq1 = q_smem.unsafe_load[width=16, alignment=16]((16 + l16) * D_HEAD + it * 16)

                ws0 = _wmma_bf16_16x16x16(aw0, b_s, ws0)
                ws1 = _wmma_bf16_16x16x16(aw1, b_s, ws1)
                qs0 = _wmma_bf16_16x16x16(aq0, b_s, qs0)
                qs1 = _wmma_bf16_16x16x16(aq1, b_s, qs1)
                barrier()
                it += 1

            # Store Delta = U - WS into u_smem (F32) and exp(G)*QS into qs_smem (BF16)
            var j_col = j_base + wid * 16 + l16
            comptime for r in range(8):
                var t0 = r * 2 + half
                var t1 = 16 + t0
                u_smem[unsafe_offset=t0 * D_HEAD + j_col] = u_smem[unsafe_offset=t0 * D_HEAD + j_col] - ws0[r]
                u_smem[unsafe_offset=t1 * D_HEAD + j_col] = u_smem[unsafe_offset=t1 * D_HEAD + j_col] - ws1[r]
                qs_smem[unsafe_offset=t0 * D_HEAD + j_col] = BFloat16(qs0[r] * exp(gamma_smem[unsafe_offset=t0]))
                qs_smem[unsafe_offset=t1 * D_HEAD + j_col] = BFloat16(qs1[r] * exp(gamma_smem[unsafe_offset=t1]))
        barrier()

        # ---------------------------------------------------------------------
        # Phase 6: O_raw = (QS + P @ Delta) * INV_SQRT_D -> RMSNorm * sigmoid(z) -> out_ptr
        #          128 threads = 1 thread per j = tid; loop t = 0..31!
        # ---------------------------------------------------------------------
        var t_out = 0
        while t_out < CHUNK:
            var acc_p = Float32(qs_smem[unsafe_offset=t_out * D_HEAD + tid])
            var p_row_off = t_out * CHUNK
            var c_i = 0
            while c_i <= t_out:
                acc_p += p_smem[unsafe_offset=p_row_off + c_i] * u_smem[unsafe_offset=c_i * D_HEAD + tid]
                c_i += 1
            var raw_o = acc_p * INV_SQRT_D
            var o_sq = warp.sum(raw_o * raw_o)
            if lane == 0:
                red_smem[unsafe_offset=wid] = o_sq
            barrier()
            var mean_sq = (
                red_smem[unsafe_offset=0] + red_smem[unsafe_offset=1]
                + red_smem[unsafe_offset=2] + red_smem[unsafe_offset=3]
            ) * Float32(1.0 / 128.0)
            var normed = raw_o * rsqrt(mean_sq + EPS) * ssm_norm_tid
            var z_raw = Float32(qkvz_ptr[unsafe_offset=(t_base + t_out) * 12288 + 8192 + h * D_HEAD + tid])
            var z_sig = Float32(1.0) / (Float32(1.0) + exp(-z_raw))
            out_ptr[unsafe_offset=(t_base + t_out) * Z_DIM + h * D_HEAD + tid] = BFloat16(normed * z_sig)
            t_out += 1
        barrier()

        # ---------------------------------------------------------------------
        # Phase 7: State Update S = exp(G_31) * S + K_g^T[128, 32] @ Delta[32, 128] via WMMA!
        #          Transpose K_g -> q_smem[128 i, 32 t] (FREE!) and Delta -> w_smem[128 j, 32 t] (FREE!)
        # ---------------------------------------------------------------------
        var g_last = gamma_smem[unsafe_offset=CHUNK - 1]
        var g_total = exp(g_last)
        var t_tr = 0
        while t_tr < CHUNK:
            var decay_t = exp(g_last - gamma_smem[unsafe_offset=t_tr])
            q_smem[unsafe_offset=tid * CHUNK + t_tr] = BFloat16(Float32(k_smem[unsafe_offset=t_tr * D_HEAD + tid]) * decay_t)
            w_smem[unsafe_offset=tid * CHUNK + t_tr] = BFloat16(u_smem[unsafe_offset=t_tr * D_HEAD + tid])
            t_tr += 1
        barrier()

        # 64 tiles of 16x16 across S[128, 128]: 4 warps x 16 tiles each (ONLY 2 WMMAs per tile!)
        var tile_id = wid
        while tile_id < 64:
            var i_t = (tile_id >> 3) * 16
            var j_t = (tile_id & 7) * 16
            var upd = SIMD[DType.float32, 8](0.0)
            var ak0 = q_smem.unsafe_load[width=16, alignment=16]((i_t + l16) * CHUNK)
            var bd0 = w_smem.unsafe_load[width=16, alignment=16]((j_t + l16) * CHUNK)
            upd = _wmma_bf16_16x16x16(ak0, bd0, upd)
            var ak1 = q_smem.unsafe_load[width=16, alignment=16]((i_t + l16) * CHUNK + 16)
            var bd1 = w_smem.unsafe_load[width=16, alignment=16]((j_t + l16) * CHUNK + 16)
            upd = _wmma_bf16_16x16x16(ak1, bd1, upd)

            var j_out = j_t + l16
            comptime for r in range(8):
                var i_out = i_t + r * 2 + half
                var s_off = s_head_base + i_out * D_HEAD + j_out
                ssm_st_ptr[unsafe_offset=s_off] = ssm_st_ptr[unsafe_offset=s_off] * g_total + upd[r]
            tile_id += 4
        barrier()

        ch += 1


@register("qwen4_gdn_prefill_wy")
struct Qwen4GDNPrefillWY:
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
        if ctx.api() == "hip" and (M & 31) == 0:
            ctx.enqueue_function[_gdn_wy_chunk32_wmma_kernel](
                o_tt.unsafe_ptr(), co_tt.unsafe_ptr(), ss_tt.unsafe_ptr(),
                q_tt.unsafe_ptr(), b_tt.unsafe_ptr(), sa_tt.unsafe_ptr(), dt_tt.unsafe_ptr(), sn_tt.unsafe_ptr(),
                Int32(M),
                grid_dim=(H_V, 1, 1), block_dim=(D_HEAD, 1, 1),
            )
            return
        ctx.enqueue_function[_gdn_recur_chunk_kernel](
            o_tt.unsafe_ptr(), co_tt.unsafe_ptr(), ss_tt.unsafe_ptr(),
            q_tt.unsafe_ptr(), b_tt.unsafe_ptr(), sa_tt.unsafe_ptr(), dt_tt.unsafe_ptr(), sn_tt.unsafe_ptr(),
            Int32(M),
            grid_dim=(H_V, 1, 1), block_dim=(D_HEAD, 1, 1),
        )
