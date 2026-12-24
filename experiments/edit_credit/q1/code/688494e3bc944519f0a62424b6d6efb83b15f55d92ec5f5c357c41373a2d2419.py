import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_kernel(X, OUT, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * n_cols
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    r = e / s
    r = tl.maximum(r, 0.0)
    tl.store(OUT + row * n_cols + offs, r, mask=mask)


@triton.jit
def _gemm_kernel(A, W, BIAS, OUT,
                 M, N, K,
                 BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
                 BLOCK_SIZE_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_SIZE_K):
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        acc += tl.dot(a, w)
        a_ptrs += BLOCK_SIZE_K
        w_ptrs += BLOCK_SIZE_K * N

    bias = tl.load(BIAS + offs_n)
    acc += bias[None, :]

    out = acc.to(A.dtype.element_ty)
    c_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, out)


def _next_pow2(x):
    p = 1
    while p < x:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        B, K = x.shape
        N = self.fc.out_features
        W = self.fc.weight
        bias = self.fc.bias

        s = torch.empty_like(x)
        _softmax_clamp_kernel[(B,)](x, s, K, BLOCK_SIZE=_next_pow2(K))

        out = torch.empty((B, N), dtype=x.dtype, device=x.device)
        BM, BN, BK = 64, 64, 64
        _gemm_kernel[(triton.cdiv(B, BM), triton.cdiv(N, BN))](
            s, W, bias, out, B, N, K,
            BLOCK_SIZE_M=BM, BLOCK_SIZE_N=BN, BLOCK_SIZE_K=BK)
        return out
