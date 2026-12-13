from extensibility import (
    Input,
    Output,
    Tensor,
    TileTensorable,
    foreach,
    register,
)
from layout import Coord
from max.gpu.host import DeviceContext
from std.math import exp


@register("fused_swiglu")
struct FusedSwiGLU:
    @staticmethod
    def execute[
        Z: Output & Tensor & TileTensorable,
        G: Input & Tensor & TileTensorable,
        U: Input & Tensor & TileTensorable,
    ](
        output: Z,
        gate: G,
        up: U,
        ctx: DeviceContext,
    ) raises where (
        Z.dtype.is_floating_point()
        and G.dtype.is_floating_point()
        and G.dtype == Z.dtype
        and U.dtype == Z.dtype
        and G.rank == Z.rank
        and U.rank == Z.rank
    ):
        var g_tt = gate.to_tile_tensor()
        var u_tt = up.to_tile_tensor()

        @always_inline
        def swiglu[
            width: Int
        ](idx: Coord) {var} -> SIMD[Z.dtype, width]:
            var g = g_tt.load[width=width](idx).cast[Z.dtype]()
            var u = u_tt.load[width=width](idx).cast[Z.dtype]()
            var sig = SIMD[Z.dtype, width](1.0) / (
                SIMD[Z.dtype, width](1.0) + exp(-g)
            )
            return g * sig * u

        foreach(swiglu, output, ctx)
