import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _sdpa_kernel(X, OUT, scaling_factor, N, BLOCK_N: tl.constexpr):
    # x: (B, N) with query = key = value = x  (single head, D = N)
    # out[b,i,:] = sum_j p[b,i,j] * x[b,j,:]
    # p[b,i,j] = softmax_j( scaling * (x[b,i,:] . x[b,j,:]) )
    b = tl.program_id(0)
    i = tl.program_id(1)
    base = b * N

    offs_n = tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    mask_m = offs_m < N

    # feature vector of row i of batch b (rank-1, [BLOCK_N])
    xi = tl.load(X + (base + i) * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)

    # Pass 1: softmax max m and denominator L over all tokens j (final m, no rescale)
    m = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    L = tl.zeros((BLOCK_N,), tl.float32)
    for j0 in tl.range(0, N, BLOCK_N):
        offs_j = j0 + offs_m
        xj = tl.load(X + (base + offs_j) * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        s = tl.sum(xi * xj, axis=0) * scaling_factor
        s = tl.where(mask_m, s, float("-inf"))
        m = tl.maximum(m, tl.max(s, axis=0))
        L = L + tl.sum(tl.exp(s - m), axis=0)

    # Pass 2: weighted sum out_i = sum_j p_j x_j  (rank-1 accumulator)
    acc = tl.zeros((BLOCK_N,), tl.float32)
    for j0 in tl.range(0, N, BLOCK_N):
        offs_j = j0 + offs_m
        xj = tl.load(X + (base + offs_j) * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        s = tl.sum(xi * xj, axis=0) * scaling_factor
        p = tl.exp(s - m)
        p = tl.where(mask_m, p, 0.0)
        acc += tl.sum(p[:, None] * xj, axis=0)

    out = (acc / L).to(OUT.dtype.element_ty)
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
        _sdpa_kernel[(B, B)](x, out, self.scaling_factor, N, BLOCK_N=BLOCK_N)
        return out
