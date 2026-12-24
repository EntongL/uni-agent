import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_dim0_kernel(X, Y,
                        M, N,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N
    mask2d = m_mask[:, None] & n_mask[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for k in range(0, pid_m * BLOCK_M + 1):
        offs_k = k * BLOCK_M + tl.arange(0, BLOCK_M)
        k_mask = offs_k < M
        kmask2d = k_mask[:, None] & n_mask[None, :]
        kbase = X + offs_k[:, None] * N + offs_n[None, :]
        kv = tl.load(kbase, mask=kmask2d, other=0.0)
        acc += tl.cumsum(kv, axis=0)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask2d)


@triton.jit
def _cumsum_dim1_kernel(X, Y,
                        M, N,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N
    mask2d = m_mask[:, None] & n_mask[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for k in range(0, pid_n * BLOCK_N + 1):
        offs_k = k * BLOCK_N + tl.arange(0, BLOCK_N)
        k_mask = offs_k < N
        kmask2d = m_mask[:, None] & k_mask[None, :]
        kbase = X + offs_m[:, None] * N + offs_k[None, :]
        kv = tl.load(kbase, mask=kmask2d, other=0.0)
        acc += tl.cumsum(kv, axis=1)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, cumsum_dim):
        super().__init__()
        self.cumsum_dim = int(cumsum_dim)

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        if x.dim() == 1:
            M = x.shape[0]
            BM = 128
            BN = 1
            _cumsum_dim0_kernel[(triton.cdiv(M, BM), 1)](x, y, M, 1, BLOCK_M=BM, BLOCK_N=BN)
            return y
        M = x.shape[0]
        N = x.numel() // M
        if self.cumsum_dim == 0:
            BM = 128
            BN = 128
            _cumsum_dim0_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](x, y, M, N, BLOCK_M=BM, BLOCK_N=BN)
        else:
            BM = 128
            BN = 128
            _cumsum_dim1_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](x, y, M, N, BLOCK_M=BM, BLOCK_N=BN)
        return y
