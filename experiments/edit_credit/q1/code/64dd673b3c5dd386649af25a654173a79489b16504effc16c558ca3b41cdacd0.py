import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_stable(x, threshold: tl.constexpr):
    # beta=1 softplus: where x > threshold: x else log(1 + exp(x))
    return tl.where(x > threshold, x, tl.log(1.0 + tl.exp(x)))


@triton.jit
def _cumsum_softplus_row(X, Out, N,
                         BM: tl.constexpr, BLOCK_N: tl.constexpr,
                         threshold: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    for i in tl.static_range(BM):
        r = pid_m * BM + i
        base = X + r * N
        xv = tl.load(base + offs_n, mask=mask_n, other=0.0)
        csum = tl.cumsum(xv, 0)
        sv = _softplus_stable(csum, threshold)
        obase = Out + r * N
        tl.store(obase + offs_n, sv, mask=mask_n)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = _next_pow2(N)
        BM = 1
        grid = (triton.cdiv(B, BM),)
        _cumsum_softplus_row[grid](x, out, N, BM=BM, BLOCK_N=BLOCK_N, threshold=20.0)
        return out
