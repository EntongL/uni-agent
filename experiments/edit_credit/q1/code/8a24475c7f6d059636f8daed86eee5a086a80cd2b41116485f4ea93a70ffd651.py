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
    # Single kernel. Grid (K, S) with K*S == N*C. Each program covers one
    # contiguous block of (n,c) pairs; within a pair it computes mean/rstd over
    # the group (H*W == M) then normalizes. No cross-pair reduction.
    p0 = tl.program_id(0)
    p1 = tl.program_id(1)
    S = tl.num_programs(1)
    NS = N * C // S  # pairs handled per p0 program

    offs = tl.arange(0, BLK_M)
    for j in tl.range(0, NS):
        idx = p0 * NS + j
        n = idx // C
        c = idx - n * C
        base = X + (n * M + c * M)
        sumv = tl.zeros((), dtype=X.dtype.element_ty)
        sumsq = tl.zeros((), dtype=X.dtype.element_ty)
        for start in tl.range(0, M, BLK_M):
            m = start + offs
            x = tl.load(base + m)
            sumv += tl.sum(x)
            sumsq += tl.sum(x * x)
        mean = sumv / M.to(X.dtype.element_ty)
        var = sumsq / M.to(X.dtype.element_ty) - mean * mean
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
        NC = N * C
        S = NC
        while S > 65535 and NC % (S // 2) == 0 and S > 1:
            S //= 2
        K = NC // S
        _gn_kernel[(K, S)](
            x, w, b, out, N, C, M, eps,
            AFFINE=affine, BLK_M=BLK_M,
        )
        return out
