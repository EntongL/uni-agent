import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    out = acc.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _tanh_matmul_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # x is the pre-activation of fc1; apply tanh(x) then matmul with fc2.
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        a = tl.math.tanh(a)
        b = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    out = acc.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _logical_and_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    res = (x > 0) & (x < 1)
    tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, intermediate_size):
        super().__init__()
        self.input_size = input_size
        self.intermediate_size = intermediate_size
        # Match reference: fc1, tanh, fc2, logical_and(x>0, x<1)
        self.fc1 = nn.Linear(input_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, input_size)

    def forward(self, x):
        dev = x.device
        dtype = x.dtype
        x = x.reshape(-1, self.input_size)
        M, K = x.shape
        inter = self.intermediate_size

        # fc1: (M,K) x (inter,K)^T -> (M,inter)  [pre-activation]
        h1 = torch.empty(M, inter, device=dev, dtype=dtype)
        _linear_kernel[(triton.cdiv(M, 32) * triton.cdiv(inter, 32),)](
            x, self.fc1.weight, self.fc1.bias, h1,
            M, inter, K, BM=32, BN=32, BK=32, num_warps=4,
        )

        # tanh(h1) then fc2: (M,inter) x (K,inter)^T -> (M,K)
        h2 = torch.empty(M, K, device=dev, dtype=dtype)
        _tanh_matmul_kernel[(triton.cdiv(M, 32) * triton.cdiv(K, 32),)](
            h1, self.fc2.weight, self.fc2.bias, h2,
            M, K, inter, BM=32, BN=32, BK=32, num_warps=4,
        )

        out = torch.empty(M, K, device=dev, dtype=torch.bool)
        n2 = M * K
        _logical_and_kernel[(triton.cdiv(n2, 128),)](h2, out, n2, BLOCK=128)
        return out
