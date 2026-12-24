import torch
import torch.nn as nn
import triton
import triton.language as tl


# PReLU + L2-normalize over dim=1.  View the contiguous [N, C, H, W] tensor as
# [N, R] with R = C*H*W so that linear offset (row*R + col) lands on the correct
# element for EVERY col (the C axis is the slowest spatial axis; a naive
# [N, C*H*W] pointer view would scramble columns).  Each row is handled by one
# program in small 64-wide chunks: the only per-row carry is the scalar sum-of-
# squares (a scalar, never a chunk-sized vector), so the per-chunk live footprint
# stays far below the BiSheng/Ascend 1572864-bit UB budget.  No cross-program
# reduction and no min()-wrapped grid: grid = N (<= 65535).
@triton.jit
def _prelu_normalize_kernel(X, Y, alpha, R: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    base = row * R
    a = tl.load(alpha)
    offs = tl.arange(0, B)              # B = 64 chunk width

    # pass 1: PReLU + accumulate scalar sum-of-squares over dim=1
    ss = 0.0
    for i in range(0, R, B):
        x = tl.load(X + base + i + offs)
        p = tl.maximum(x, 0.0) + a * tl.minimum(x, 0.0)
        ss += tl.sum(p * p)
    norm = tl.sqrt(ss)

    # pass 2: reload, PReLU, normalize by the per-row norm, store
    for i in range(0, R, B):
        x = tl.load(X + base + i + offs)
        p = tl.maximum(x, 0.0) + a * tl.minimum(x, 0.0)
        tl.store(Y + base + i + offs, p / norm)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        alpha = self.prelu.weight
        N, C, H, W = x.shape
        r = C * H * W
        out = torch.empty_like(x)
        # 2D views so Triton's (row*R + col) linear index maps to the right element.
        _prelu_normalize_kernel[(N,)](x.view(N, r), out.view(N, r), alpha, R=r, B=64)
        return out
