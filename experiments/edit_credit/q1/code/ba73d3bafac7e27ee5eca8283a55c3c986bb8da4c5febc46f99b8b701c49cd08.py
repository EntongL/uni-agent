import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(
    X, OUT,
    C, H, W, R,
    dims,
    SF,
    BLOCK_C: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    # Spatial layout (h, w) with w fastest; reduce axis is C.
    #   dims == 1  -> x[N, C, H, W]  (N = R)
    #   dims == 0  -> x[C, N, H, W]  (N = R)
    # Each program owns a contiguous [0, R) slice of one spatial position (h, w).
    # The slice is a C x R block that is contiguous in memory.
    #   dims == 1:  base = (n*C + c)*R + s
    #   dims == 0:  base = c*R*H + (n*H + h)*W + w
    # Phase 1: reduce max over C for the slice -> scalar.
    # Phase 2: re-read the slice and store x * SF * max.
    n = tl.program_id(0)
    hw = tl.program_id(1)
    RPB = tl.num_programs(0)
    R0 = n * RPB
    R1 = tl.minimum(R0 + R, R)

    offs_c = tl.arange(0, BLOCK_C)
    offs_r = tl.arange(0, BLOCK_R)
    mc = offs_c < C

    # --- Phase 1: max over the channel axis for this program's slice ---
    # maxv is a [1] tensor so the loop-carried type stays consistent each iter.
    maxv = tl.full([1], -float("inf"), dtype=X.dtype.element_ty)
    for r in range(R0, R1, BLOCK_R):
        off_r = r + offs_r
        mr = off_r < R1
        s = hw * RPB + off_r[:, None]
        if dims == 1:
            base = (n * C + offs_c[None, :]) * R + s
        else:
            base = (offs_c[None, :] * (R * H) + (n * H + s // W)) * W + (s % W)
        m2 = (mr[:, None] & mc[None, :])
        vals = tl.load(X + base, mask=m2, other=-float("inf"))
        maxv = tl.maximum(maxv, tl.max(vals, 1)[None, :])
    maxv = tl.max(maxv, 0)

    # --- Phase 2: elementwise multiply by SF and the per-slice max ---
    for r in range(R0, R1, BLOCK_R):
        off_r = r + offs_r
        mr = off_r < R1
        s = hw * RPB + off_r[:, None]
        if dims == 1:
            base = (n * C + offs_c[None, :]) * R + s
        else:
            base = (offs_c[None, :] * (R * H) + (n * H + s // W)) * W + (s % W)
        m2 = (mr[:, None] & mc[None, :])
        vals = tl.load(X + base, mask=m2)
        out = vals * SF * maxv
        tl.store(OUT + base, out, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.dims = dims
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if self.dims == 1:
            N, C, H, W = x.shape
        else:
            C, N, H, W = x.shape
        R = H * W

        # --- launch config (host-side arithmetic only, no torch reduce) ---
        # grid_hw = HW (one program per spatial location); grid[0] = RPB splits
        # the spatial axis R so every program owns a non-empty slice.
        # HW * RPB <= HW * min(R, 65535 // HW) <= 65535, and RPB <= 65535.
        C_pow2 = 1
        while C_pow2 < C:
            C_pow2 *= 2
        HW = H * W
        max_rpb = 65535 // HW
        if max_rpb < 1:
            max_rpb = 1
        RPB = R if R < max_rpb else max_rpb
        rpb_pow2 = 1
        while rpb_pow2 < RPB:
            rpb_pow2 *= 2
        BLOCK_R = min(64, max(1, rpb_pow2))

        grid = (RPB, HW)
        _max_multiply_kernel[grid](
            x, out, C, H, W, R, self.dims, float(self.scaling_factor),
            BLOCK_C=C_pow2, BLOCK_R=BLOCK_R,
        )
        return out
