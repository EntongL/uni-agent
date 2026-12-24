import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear1_kernel(
    x_ptr, w1_ptr, b1_ptr, hidden_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M

    a_ptrs = x_ptr + (offs_m[:, None] * K) + tl.arange(0, BK)[None, :]
    b_ptrs = w1_ptr + (offs_n[:, None] * K) + tl.arange(0, BK)[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BK
        b_ptrs += BK
    bias1 = tl.load(b1_ptr + offs_n)
    hidden = acc + bias1[None, :]

    out_ptrs = hidden_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, hidden.to(hidden_ptr.dtype.element_ty), mask=mask_m[:, None])


@triton.jit
def _linear2_kernel(
    hidden_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N, L,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = L // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M

    a_ptrs = hidden_ptr + (offs_m[:, None] * N) + tl.arange(0, BK)[None, :]
    b_ptrs = w2_ptr + (offs_n[:, None] * N) + tl.arange(0, BK)[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, N, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BK
        b_ptrs += BK
    bias2 = tl.load(b2_ptr + offs_n)
    result = acc + bias2[None, :]

    out_ptrs = out_ptr + (offs_m[:, None] * L) + offs_n[None, :]
    tl.store(out_ptrs, result.to(out_ptr.dtype.element_ty), mask=mask_m[:, None])


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))
        self.input_features = input_features
        self.hidden_features = hidden_features
        self.output_features = output_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self.hidden_features
        K = self.input_features
        L = self.output_features

        hidden = torch.empty((M, N), device=x.device, dtype=x.dtype)
        out = torch.empty((M, L), device=x.device, dtype=x.dtype)

        BM = _next_pow2(M)
        BN1 = 64
        BK1 = 32
        grid1 = (1 * (N // BN1),)
        _linear1_kernel[grid1](
            x, self.weight1, self.bias1, hidden,
            M, N, K,
            BM=BM, BN=BN1, BK=BK1,
        )

        BN2 = 64
        BK2 = 32
        grid2 = (1 * (L // BN2),)
        _linear2_kernel[grid2](
            hidden, self.weight2, self.bias2, out,
            M, N, L,
            BM=BM, BN=BN2, BK=BK2,
        )
        return out
