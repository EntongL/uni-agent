import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(X, OUT, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # Softmax over dim=0 (rows, length M), then count_nonzero over dim=0 -> shape (N,).
    # Each program owns a contiguous column block [j0, j0+BN).
    j0 = tl.program_id(0) * BN
    offs_j = j0 + tl.arange(0, BN)
    jmask = offs_j < N

    # ---- online softmax statistics over rows ----
    m_i = tl.full([BN], float('-inf'), tl.float32)
    l_i = tl.zeros([BN], tl.float32)
    for m in range(0, M, BM):
        offs_m = m + tl.arange(0, BM)
        offs = offs_m[:, None] * N + offs_j[None, :]
        mask = (offs_m[:, None] < M) & jmask[None, :]
        x = tl.load(X + offs, mask=mask, other=float('-inf')).to(tl.float32)
        m_new = tl.maximum(m_i, tl.max(x, 0))
        l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new[:, None]), 0)
        m_i = m_new

    # ---- count_nonzero of the (positive) softmax over rows, accumulated ----
    cnt = tl.zeros([BN], tl.int32)
    for m in range(0, M, BM):
        offs_m = m + tl.arange(0, BM)
        offs = offs_m[:, None] * N + offs_j[None, :]
        mask = (offs_m[:, None] < M) & jmask[None, :]
        x = tl.load(X + offs, mask=mask, other=float('-inf')).to(tl.float32)
        e = tl.exp(x - m_i[None, :])  # > 0 for every finite input
        nz = tl.sum((e > 0.0).to(tl.int32), 0)
        cnt += nz
    tl.store(OUT + offs_j, cnt, mask=jmask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((N,), device=x.device, dtype=torch.int32)
        BN = 128
        BM = 64
        grid = (triton.cdiv(N, BN),)
        _softmax_count_nonzero_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
