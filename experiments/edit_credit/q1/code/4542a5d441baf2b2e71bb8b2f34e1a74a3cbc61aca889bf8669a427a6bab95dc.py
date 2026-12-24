import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_apply_kernel(
    X, W, B, Mean, Rstd, Out,
    N, C, M, eps,
    AFFINE: tl.constexpr,
    BLK_M: tl.constexpr,
):
    # grid (N*C, 1): program p0 normalizes one (n, c) channel over the spatial dim.
    p0 = tl.program_id(0)
    n = p0 // C
    c = p0 - n * C
    offs = tl.arange(0, BLK_M)
    base = X + (n * M + c * M)

    # Per-channel (== per-group here: num_groups == num_channels) statistics,
    # computed directly from x and cached to Mean/Rstd[n, c] for the affine pass.
    acc = tl.zeros((BLK_M,), dtype=X.dtype.element_ty)
    for start in tl.range(0, M, BLK_M):
        acc += tl.load(base + start + offs)
    mean = tl.sum(acc) / M.to(X.dtype.element_ty)
    var = (tl.sum(acc * acc) / M.to(X.dtype.element_ty)) - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(Mean + n * C + c, mean)
    tl.store(Rstd + n * C + c, rstd)

    # Affine normalization (group == channel, so the per-channel affine weights apply).
    out_base = Out + (n * M + c * M)
    if AFFINE:
        w = tl.load(W + c)
        b = tl.load(B + c)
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
        _gn_apply_kernel[(N * C, 1)](
            x, w, b, mean, rstd, out, N, C, M, eps,
            AFFINE=affine, BLK_M=BLK_M,
        )
        return out
