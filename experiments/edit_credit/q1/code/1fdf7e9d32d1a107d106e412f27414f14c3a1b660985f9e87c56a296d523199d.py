import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """out[m, n] = relu(sum_k x[m, k] * w[n, k]) + b[n]   (y = x @ W^T + b)

    Accumulated in fp16 to mirror the reference nn.Linear fp16 GEMM rounding.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float16)
    for _k in range(0, K, BK):
        k_mask = offs_k < K
        a = tl.load(x_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[:, None] & k_mask[None, :], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        acc = acc.to(tl.float16)  # round partial to fp16 (match reference)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0.0)  # ReLU

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    """Row-wise softmax over the last (N) dimension. Grid: (M,)."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(out_ptr + row * N + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _gemm_hardtanh_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                          M, N, K,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """out[m, n] = hardtanh(sum_k x[m, k] * w[n, k]) + b[n]  (clamp to [-1, 1])

    Accumulated in fp16 to mirror the reference nn.Linear fp16 GEMM rounding.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float16)
    for _k in range(0, K, BK):
        k_mask = offs_k < K
        a = tl.load(x_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[:, None] & k_mask[None, :], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        acc = acc.to(tl.float16)  # round partial to fp16 (match reference)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.minimum(tl.maximum(acc, -1.0), 1.0)  # Hardtanh(-1, 1)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, K = x.shape
        H = self.fc1.out_features
        C = self.fc2.out_features

        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        # fc1 + ReLU
        h = torch.empty((M, H), dtype=x.dtype, device=x.device)
        BM1, BN1, BK1 = 64, 64, 32
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(H, BN1))
        _gemm_relu_kernel[grid1](x, w1, b1, h, M, H, K,
                                 BM=BM1, BN=BN1, BK=BK1)

        # softmax over dim=1 (row)
        sm = torch.empty((M, H), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(H)
        _softmax_kernel[(M,)](h, sm, H, BLOCK_SIZE=BLOCK)

        # fc2 + Hardtanh
        out = torch.empty((M, C), dtype=x.dtype, device=x.device)
        BM2, BN2, BK2 = 16, 16, 32
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(C, BN2))
        _gemm_hardtanh_kernel[grid2](sm, w2, b2, out, M, C, H,
                                     BM=BM2, BN=BN2, BK=BK2)
        return out
