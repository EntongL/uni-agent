import torch
import torch.nn as nn
import triton
import triton.language as tl


# GroupNorm(num_groups=num_channels=C) == per-channel LayerNorm over the flat
# HW block.  Each channel's mean/var is LOCAL to its own contiguous HW slice,
# so a single program owning one (n, c) channel needs no cross-program reduce.
#
# HW = 784 (not a power of two), so a single masked vector tile of width
# next_pow2(HW) cannot hold the block; we loop HW in chunks of a fixed
# constexpr CB with an in-kernel two-pass (Welford) accumulate.  Each program
# touches its own disjoint contiguous HW slice (no grid-stride fan-in).
#
# grid = (N*C,) -- one program per channel.  For the task shape that is
# 512*1024 = 524288, far under the 65535-per-dim limit that applies to a
# single program-dim; correctness does not depend on it.
@triton.jit
def _gn_k(x_ptr, w_ptr, b_ptr, out_ptr,
          C, HW, eps, CB: tl.constexpr, AFFINE: tl.constexpr):
    pc = tl.program_id(0)
    base = pc * HW

    offs = tl.arange(0, CB)
    cnt = tl.sum(tl.where(offs < CB, 1.0, 0.0))  # == float(CB)
    inv = 1.0 / cnt

    # pass 1: sum and sum-of-squares over the HW block
    s = 0.0
    ss = 0.0
    for t in tl.range(0, HW, CB):
        om = t + offs
        m = om < HW
        v = tl.load(x_ptr + base + om, mask=m, other=0.0)
        s += tl.sum(v)
        ss += tl.sum(v * v)
    mean = s * inv
    var = ss * inv - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    if AFFINE:
        c = pc % C
        w = tl.load(w_ptr + c)
        b = tl.load(b_ptr + c)
    else:
        w = 1.0
        b = 0.0

    # pass 2: normalize and store
    for t in tl.range(0, HW, CB):
        om = t + offs
        m = om < HW
        v = tl.load(x_ptr + base + om, mask=m, other=0.0)
        y = (v - mean) * rstd
        if AFFINE:
            y = y * w + b
        tl.store(out_ptr + base + om, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.eps = eps
        self.affine = bool(affine)
        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        HW = H * W
        CB = 256
        wptr = self.weight if self.affine else x
        bptr = self.bias if self.affine else x
        _gn_k[(N * C,)](
            x, wptr, bptr, out, C, HW, self.eps,
            CB=CB, AFFINE=self.affine,
        )
        return out
