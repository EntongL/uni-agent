import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(
    X, OUT,
    N, C, H, W, R,
    dims,
    SF,
    BLOCK_R: tl.constexpr,
):
    # Reduce axis is C; spatial layout (h, w) with w fastest.
    #   dims == 1  -> x[N, C, H, W]   x[n,c,h,w] = x[c] + ((n*H+h)*W+w)
    #   dims == 0  -> x[C, N, H, W]   x[c,n,h,w] = x[n] + (c*H+h)*W+w
    # Each program owns one spatial location (n, h, w) and the whole C axis.
    # Phase 1: max over C for this location -> scalar.
    # Phase 2: store x * SF * max over the C axis.
    pid = tl.program_id(0)
    n = pid // (H * W)
    hw = pid % (H * W)
    h = hw // W
    w = hw % W

    offs_c = tl.arange(0, BLOCK_R)
    mcb = offs_c < C

    # --- Phase 1: max over the channel axis for this (n, h, w) ---
    maxv = -float("inf")
    for c0 in range(0, C, BLOCK_R):
        c0b = c0 + offs_c
        if dims == 1:
            base = ((n * C + c0b) * H + h) * W + w
        else:
            base = ((c0b * N + n) * H + h) * W + w
        m2 = mcb
        vals = tl.load(X + base, mask=m2, other=-float("inf"))
        cmax = tl.max(tl.max(vals, 0)[None, :], 0)
        maxv = tl.maximum(maxv, cmax)

    # --- Phase 2: elementwise multiply by SF and the per-location max ---
    for c0 in range(0, C, BLOCK_R):
        c0b = c0 + offs_c
        if dims == 1:
            base = ((n * C + c0b) * H + h) * W + w
        else:
            base = ((c0b * N + n) * H + h) * W + w
        m2 = mcb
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
        BLOCK_R = min(32, max(1, C))
        grid = (N * H * W,)
        _max_multiply_kernel[grid](
            x, out, N, C, H, W, R, self.dims, float(self.scaling_factor),
            BLOCK_R=BLOCK_R,
        )
        return out
