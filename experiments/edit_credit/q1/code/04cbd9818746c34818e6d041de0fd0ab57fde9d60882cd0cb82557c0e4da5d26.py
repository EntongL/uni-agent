import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_channel_kernel(
    X, W, B, Out,
    M,            # number of spatial elements per channel (H*W)
    eps,
    BLK_M: tl.constexpr,
    AFFINE: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    base = X + (pid_n * M + pid_c * M)
    offs = tl.arange(0, BLK_M)
    mask = offs < M

    # pass 1: mean and variance
    sumv = tl.zeros((), dtype=X.dtype.element_ty)
    sumsq = tl.zeros((), dtype=X.dtype.element_ty)
    for start in tl.range(0, M, BLK_M):
        m = start + offs
        mm = m < M
        x = tl.load(base + m, mask=mm, other=0.0)
        sumv += tl.sum(x)
        sumsq += tl.sum(x * x)
    mean = sumv / M
    var = sumsq / M - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    if AFFINE:
        w = tl.load(W + pid_c)
        b = tl.load(B + pid_c)
    out_base = Out + (pid_n * M + pid_c * M)
    for start in tl.range(0, M, BLK_M):
        m = start + offs
        mm = m < M
        x = tl.load(base + m, mask=mm, other=0.0)
        y = (x - mean) * rstd
        if AFFINE:
            y = y * w + b
        tl.store(out_base + m, y, mask=mm)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.group_norm = nn.GroupNorm(
            num_groups=num_features, num_channels=num_features, eps=eps, affine=affine
        )

    def forward(self, x):
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        M = H * W
        eps = self.group_norm.eps
        affine = self.group_norm.affine
        if affine:
            w = self.group_norm.weight
            b = self.group_norm.bias
        else:
            w = x  # dummy, not used
            b = x

        BLK_M = triton.next_power_of_2(M)
        grid = (N, C)
        _gn_channel_kernel[grid](
            x, w, b, out, M, eps,
            BLK_M=BLK_M,
            AFFINE=affine,
        )
        return out
