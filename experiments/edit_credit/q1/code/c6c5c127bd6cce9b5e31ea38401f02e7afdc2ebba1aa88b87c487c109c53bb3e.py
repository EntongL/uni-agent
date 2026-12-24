import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_kernel(
    x_ptr, y_ptr, t_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # t = x @ y, x: [M, K], y: [K, N], t: [M, N]
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    y_ptrs = y_ptr + (offs_k[:, None] * N) + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x_tile = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        y_tile = tl.load(y_ptrs, mask=n_mask[None, :], other=0.0)
        acc += tl.dot(x_tile, y_tile)
        x_ptrs += BK
        y_ptrs += BK * N

    t_ptrs = t_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(t_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _linear_glu_kernel(
    t_ptr, w_ptr, b_ptr, out_ptr,
    M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # t: [M, K], w: [N, K], b: [N]
    # full = t @ w.T + b : [M, N]
    # GLU: out = full[:, :N/2] * sigmoid(full[:, N/2:]) : [M, N/2]
    half_n = N // 2
    pid = tl.program_id(0)
    num_n = half_n // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M

    # Compute first half: a = t @ w[:half_n].T + b[:half_n]
    t_ptrs = t_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = w_ptr + (offs_n[None, :] * K) + offs_k[:, None]

    acc_a = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        t_tile = tl.load(t_ptrs, mask=m_mask[:, None], other=0.0)
        w_tile = tl.load(w_ptrs)
        acc_a += tl.dot(t_tile, w_tile)
        t_ptrs += BK
        w_ptrs += BK

    b_a = tl.load(b_ptr + offs_n)
    acc_a += b_a[None, :]

    # Compute second half: b_ = t @ w[half_n:].T + b[half_n:]
    offs_n2 = offs_n + half_n
    w_ptrs2 = w_ptr + (offs_n2[None, :] * K) + offs_k[:, None]

    acc_b = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        t_tile2 = tl.load(t_ptr + (offs_m[:, None] * K) + (k + offs_k)[None, :], mask=m_mask[:, None], other=0.0)
        w_tile2 = tl.load(w_ptrs2)
        acc_b += tl.dot(t_tile2, w_tile2)
        w_ptrs2 += BK

    b_b = tl.load(b_ptr + offs_n2)
    acc_b += b_b[None, :]

    # GLU: out = a * sigmoid(b)
    result = acc_a * tl.sigmoid(acc_b)

    out_ptrs = out_ptr + (offs_m[:, None] * half_n) + offs_n[None, :]
    tl.store(out_ptrs, result, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear = nn.Linear(input_size, hidden_size * 2)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        K = self.input_size
        N = self.hidden_size * 2
        half_n = self.hidden_size

        t = torch.empty((M, K), device=x.device, dtype=torch.float32)
        out = torch.empty((M, half_n), device=x.device, dtype=x.dtype)

        w = self.linear.weight  # [N, K]
        b = self.linear.bias    # [N]

        # Kernel 1: t = x @ y
        BM1, BN1, BK1 = 32, 32, 32
        grid1 = ((M // BM1) * (K // BN1),)
        _mm_kernel[grid1](x, y, t, M, K, K, BM=BM1, BN=BN1, BK=BK1)

        # Kernel 2: GLU linear
        BM2, BN2, BK2 = 32, 32, 32
        grid2 = ((M // BM2) * (half_n // BN2),)
        _linear_glu_kernel[grid2](t, w, b, out, M, K, N, BM=BM2, BN=BN2, BK=BK2)

        return out
