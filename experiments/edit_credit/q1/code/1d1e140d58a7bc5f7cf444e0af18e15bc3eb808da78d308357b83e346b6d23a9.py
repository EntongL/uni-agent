import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Mathematically identical to softmax, but computed elementwise:
    #   p_i = exp(x_i - M) / sum(exp(x - M))   (M = max over the row)
    # i.e. p_i = exp(x_i - M) * (1 / S)  with S = sum(exp(x - M)).
    # No per-element (x_i - x_max) subtraction, no per-element division.
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf')).to(tl.float32)
    M = tl.max(x, 0)
    e = tl.exp(x - M)
    S = tl.sum(e, 0)
    r = 1.0 / S
    p = e * r
    p = tl.maximum(p, 0.0)
    tl.store(out_ptr + row * N + offs, p, mask=mask)


@triton.jit
def _gemm_kernel(a_ptr, w_ptr, b_ptr, c_ptr,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(a, w, acc)
        a_ptrs += BK
        w_ptrs += BK * N

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += bias[None, :]
    c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)
        self.num_classes = num_classes
        self.in_features = 1024

    def forward(self, x):
        M = x.shape[0]
        K = self.in_features
        N = self.num_classes
        x = x.contiguous()
        sm = torch.empty((M, K), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 1024
        _softmax_kernel[(M,)](x, sm, K, BLOCK_SIZE=BLOCK_SIZE)
        w = self.fc.weight  # [N, K]
        b = self.fc.bias    # [N]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_kernel[grid](sm, w, b, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
