import torch
import torch.nn as nn
import triton
import triton.language as tl


def _pow2_divisor(M, maxblk):
    # Largest power-of-two tile that evenly divides M and is <= maxblk.
    # M = H*W is a product of dims; a pow2 divisor never exceeds M, so no
    # masking is ever needed and there are no wasted lanes.
    blk = maxblk
    while blk > 1 and (M % blk) != 0:
        blk //= 2
    return blk


@triton.jit
def _gn_stats_kernel(
    X, Mean, Rstd,
    M, eps,
    BLK_M: tl.constexpr,
):
    # grid (N*C, 1): program p0 computes the spatial mean/rstd of one channel.
    p0 = tl.program_id(0)
    offs = tl.arange(0, BLK_M)
    base = X + p0 * M
    acc = tl.zeros((BLK_M,), dtype=X.dtype.element_ty)
    for start in tl.range(0, M, BLK_M):
        acc += tl.load(base + start + offs)
    mean = tl.sum(acc) / M.to(X.dtype.element_ty)
    rstd = tl.rsqrt((tl.sum(acc * acc) / M.to(X.dtype.element_ty)) - mean * mean + eps)
    tl.store(Mean + p0, mean)
    tl.store(Rstd + p0, rstd)


@triton.jit
def _gn_apply_kernel(
    X, W, B, Mean, Rstd, Out,
    M,
    AFFINE: tl.constexpr,
    BLK_M: tl.constexpr,
):
    # grid (N*C, 1): program p0 normalizes one (n, c) channel over the spatial dim.
    p0 = tl.program_id(0)
    offs = tl.arange(0, BLK_M)
    base = X + p0 * M
    out_base = Out + p0 * M
    mean = tl.load(Mean + p0)
    rstd = tl.load(Rstd + p0)
    if AFFINE:
        w = tl.load(W + p0)
        b = tl.load(B + p0)
    for start in tl.range(0, M, BLK_M):
        m = start + offs
        x = tl.load(base + m)
        y = (x - mean) * rstd
        if AFFINE:
            y = y * w + b
        tl.store(out_base + m, y)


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
        dev = x.device
        if affine:
            w = self.group_norm.weight
            b = self.group_norm.bias
        else:
            w = x
            b = x

        mean = torch.empty(N * C, device=dev, dtype=x.dtype)
        rstd = torch.empty(N * C, device=dev, dtype=x.dtype)
        BLK_M = _pow2_divisor(M, 1024)
        grid = (N * C, 1)
        _gn_stats_kernel[grid](x, mean, rstd, M, eps, BLK_M=BLK_M)
        _gn_apply_kernel[grid](
            x, w, b, mean, rstd, out, M,
            AFFINE=affine, BLK_M=BLK_M,
        )
        return out
