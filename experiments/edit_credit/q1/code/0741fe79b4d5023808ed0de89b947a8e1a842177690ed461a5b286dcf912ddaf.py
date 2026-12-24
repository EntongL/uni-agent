import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = tl.maximum(x, 0.0)
    x = tl.minimum(x, 1.0)
    # second hardtanh pass (idempotent on [0,1], keep it explicit per reference)
    x = tl.maximum(x, 0.0)
    x = tl.minimum(x, 1.0)
    tl.store(y_ptr + offsets, x, mask=mask)


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        k_mask = offs_k < K
        a_mask = mask_m[:, None] & k_mask[None, :]
        w_mask = mask_n[:, None] & k_mask[None, :]
        a = tl.load(x_ptrs, mask=a_mask, other=0.0)
        w = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc = tl.dot(a, tl.trans(w), acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        B, K = x.shape
        N = self.out_features

        # hardtanh pass via Triton
        y = torch.empty_like(x)
        n_elements = x.numel()
        HT_BLOCK = 1024
        _hardtanh_kernel[(triton.cdiv(n_elements, HT_BLOCK),)](x, y, n_elements, BLOCK_SIZE=HT_BLOCK)

        # linear (GEMM + bias) via Triton
        w = self.linear.weight
        b = self.linear.bias
        out = torch.empty((B, N), dtype=x.dtype, device=x.device)

        BM = 32
        BN = 64
        BK = 32
        grid = (triton.cdiv(B, BM), triton.cdiv(N, BN))
        _linear_kernel[grid](y, w, b, out, B, N, K, BM=BM, BN=BN, BK=BK)
        return out
