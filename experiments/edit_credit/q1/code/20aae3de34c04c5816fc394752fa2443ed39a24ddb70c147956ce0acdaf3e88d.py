import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(
    X, W, B, Out,
    N, C, M, eps,
    AFFINE: tl.constexpr,
    BLK_M: tl.constexpr,
):
    # Fixed grid of G programs (dim0). Each tile (n,c) is handled by exactly one
    # program p = tile % G; a program loops tiles p, p+G, p+2G, ... (stride G) so
    # every tile stays contiguous in linear index space. For each tile we compute
    # the group mean/rstd over the spatial dim (H*W == M) then normalize.
    G = tl.num_programs(0)
    p = tl.program_id(0)
    NC = N * C
    offs = tl.arange(0, BLK_M)
    Mf = M.to(X.dtype.element_ty)
    for tile in tl.range(p, NC, G):
        n = tile // C
        c = tile - n * C
        base = X + (n * M + c * M)
        sumv = tl.zeros((), dtype=X.dtype.element_ty)
        sumsq = tl.zeros((), dtype=X.dtype.element_ty)
        for start in tl.range(0, M, BLK_M):
            m = start + offs
            x = tl.load(base + m)
            sumv += tl.sum(x)
            sumsq += tl.sum(x * x)
        mean = sumv / Mf
        var = sumsq / Mf - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps)
        if AFFINE:
            w = tl.load(W + c)
            b = tl.load(B + c)
        out_base = Out + (n * M + c * M)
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

        BLK_M = triton.next_power_of_2(M)
        _gn_kernel[(256,)](
            x, w, b, out, N, C, M, eps,
            AFFINE=affine, BLK_M=BLK_M,
        )
        return out
