import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(
    X, Mean, Rstd,
    M, eps,
    BLK_M: tl.constexpr,
):
    # grid (N*C, 1): program p0 reduces ONE channel's spatial dim (a contiguous
    # x[0 : M] slice at offset p0*M) and caches its mean/rstd to Mean[p0], Rstd[p0].
    # p0 indexes a single (n,c) channel, so there is no scalar channel division.
    p0 = tl.program_id(0)
    offs = tl.arange(0, BLK_M)
    base = X + p0 * M
    acc = tl.zeros((BLK_M,), dtype=X.dtype.element_ty)
    for start in tl.range(0, M, BLK_M):
        acc += tl.load(base + start + offs)
    mean = tl.sum(acc) / M.to(X.dtype.element_ty)
    rstd = tl.rsqrt(tl.sum(acc * acc) / M.to(X.dtype.element_ty) - mean * mean + eps)
    tl.store(Mean + p0, mean)
    tl.store(Rstd + p0, rstd)


@triton.jit
def _gn_apply_kernel(
    X, W, B, Mean, Rstd, Out,
    M, eps,
    AFFINE: tl.constexpr,
    BLK_M: tl.constexpr,
):
    # grid (N*C, 1): program p0 normalizes one (n, c) channel.  It recomputes the
    # exact same per-channel mean/rstd the stats kernel cached (bit-identical: same
    # x, same reduction, same order), so no cross-program gather is needed.  The
    # affine uses the per-channel weight/bias w[p0], b[p0] (group == channel).
    p0 = tl.program_id(0)
    offs = tl.arange(0, BLK_M)
    base = X + p0 * M
    out_base = Out + p0 * M

    acc = tl.zeros((BLK_M,), dtype=X.dtype.element_ty)
    for start in tl.range(0, M, BLK_M):
        acc += tl.load(base + start + offs)
    mean = tl.sum(acc) / M.to(X.dtype.element_ty)
    rstd = tl.rsqrt(tl.sum(acc * acc) / M.to(X.dtype.element_ty) - mean * mean + eps)
    tl.store(Mean + p0, mean)
    tl.store(Rstd + p0, rstd)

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
        BLK_M = triton.next_power_of_2(M)
        _gn_stats_kernel[(N * C, 1)](x, mean, rstd, M, eps, BLK_M=BLK_M)
        _gn_apply_kernel[(N * C, 1)](
            x, w, b, mean, rstd, out, M, eps,
            AFFINE=affine, BLK_M=BLK_M,
        )
        return out
