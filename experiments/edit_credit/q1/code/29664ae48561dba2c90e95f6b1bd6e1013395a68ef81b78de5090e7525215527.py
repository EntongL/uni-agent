import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _sdpa_row_kernel(X, OUT, scaling_factor, N, BLOCK_N: tl.constexpr):
    b = tl.program_id(0)
    i = tl.program_id(1)
    base = b * N
    offs_n = tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    mask_m = offs_m < N

    # feature vector of query/key/value row i (shape [BLOCK_N])
    xi = tl.load(X + (base + i) * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)

    # Pass 1: running-max softmax numerator/denominator
    mrow = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    lrow = tl.zeros((BLOCK_N,), tl.float32)
    for j0 in tl.range(0, N, BLOCK_N):
        offs_j = j0 + offs_m
        xj = tl.load(X + (base + offs_j) * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        s = tl.sum(xi * xj, axis=1) * scaling_factor
        s = tl.where(mask_m, s, float("-inf"))
        mnew = tl.maximum(mrow, tl.max(s, axis=0))
        alpha = tl.exp(mrow - mnew)
        p = tl.exp(s - mnew)
        lrow = lrow * alpha + tl.sum(p, axis=0)
        mrow = mnew

    # Pass 2: weighted sum out_i = sum_j p_j * x_j
    acc = tl.zeros((BLOCK_N,), tl.float32)
    for j0 in tl.range(0, N, BLOCK_N):
        offs_j = j0 + offs_m
        xj = tl.load(X + (base + offs_j) * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        s = tl.sum(xi * xj, axis=1) * scaling_factor
        p = tl.exp(s - mrow)
        p = tl.where(mask_m, p, 0.0)
        acc += tl.sum(p * xj, axis=0)

    out = acc / lrow
    out = out.to(X.dtype.element_ty)
    tl.store(OUT + (base + i) * N + offs_n, out, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = max(16, triton.next_power_of_2(N))
        _sdpa_row_kernel[(B, B)](x, out, self.scaling_factor, N, BLOCK_N=BLOCK_N)
        return out
