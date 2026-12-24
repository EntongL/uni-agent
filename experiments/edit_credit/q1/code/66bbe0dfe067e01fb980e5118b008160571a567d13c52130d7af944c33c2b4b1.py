import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(
    X, OUT,
    N, C, H, W,
    SF,
    BLOCK_C: tl.constexpr,
):
    # Reference:  out = x * SF * max(x, dim=1, keepdim=True)
    #   x: [N, C, H, W] contiguous.  Reduce axis C (dims==1), per (n, h, w).
    #   dims==1: x[n,c,h,w] = x[c] + ((n*H+h)*W+w).
    #
    # Program p owns one spatial location (n, h, w) and the whole contiguous C
    # axis (stride 1 in memory).  C is processed in ONE vector tile of width
    # BLOCK_C (BLOCK_C >= C), so max is a direct tl.max over that tile -- a
    # type-stable scalar with no loop-carried reduction.
    p = tl.program_id(0)
    n = p // (H * W)
    hw = p % (H * W)
    h = hw // W
    w = hw % W

    offs_c = tl.arange(0, BLOCK_C)
    mcb = offs_c < C
    base = ((n * C + offs_c) * H + h) * W + w

    # Phase 1: max over the contiguous C axis for this (n, h, w).
    vals = tl.load(X + base, mask=mcb, other=-float("inf"))
    maxv = tl.max(vals)

    # Phase 2: out = x * SF * maxv.
    out = vals * SF * maxv
    tl.store(OUT + base, out, mask=mcb)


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
        # One program per spatial location (n, h, w); the contiguous C axis is
        # handled in a single vector tile.  Grid is 1-D of size N*H*W (== 65536
        # for the reference shape); the channel axis never enters the program
        # count, so the launch stays within the device coreDim limit.
        BLOCK_C = 1
        while BLOCK_C < C:
            BLOCK_C *= 2
        grid = (N * H * W,)
        _max_multiply_kernel[grid](
            x, out, N, C, H, W, float(self.scaling_factor),
            BLOCK_C=BLOCK_C,
        )
        return out
