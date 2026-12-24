import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _logical_or_mask_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    m = (x > 0) | (x < 1)
    tl.store(OUT + offs, m.to(tl.float32), mask=mask)


@triton.jit
def _linear_kernel(MASK, W, B, OUT,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(MASK + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        M, K = x2d.shape
        N = self.linear.out_features
        W = self.linear.weight
        b = self.linear.bias

        mask = torch.empty((M * K,), dtype=torch.float32, device=x.device)
        Ntot = M * K
        BLOCK = 1024
        _logical_or_mask_kernel[(triton.cdiv(Ntot, BLOCK),)](x2d, mask, Ntot, BLOCK_SIZE=BLOCK)
        mask = mask.reshape(M, K)

        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_kernel[grid](mask, W, b, out, M, N, K, BM=BM, BN=BN, BK=BK)

        return out.reshape(orig_shape[:-1] + (N,))
