import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_linear_kernel(x_ptr, w_ptr, b_ptr, y_ptr,
                        M, N,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # y = sin(x) @ w.T + b
    # x: (M, N), w: (N, N), b: (N,), y: (M, N)
    pid = tl.program_id(0)
    num_n_blocks = N // BN
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_offsets = m_start + tl.arange(0, BM)
    n_offsets = n_start + tl.arange(0, BN)
    m_mask = m_offsets < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, N, BK):
        k_offsets = k_start + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + m_offsets[:, None] * N + k_offsets[None, :],
                         mask=m_mask[:, None], other=0.0)
        x_tile = tl.sin(x_tile)
        w_tile = tl.load(w_ptr + k_offsets[:, None] * N + n_offsets[None, :])
        acc += tl.dot(x_tile, w_tile)

    bias = tl.load(b_ptr + n_offsets)
    acc += bias[None, :]

    tl.store(y_ptr + m_offsets[:, None] * N + n_offsets[None, :], acc,
             mask=m_mask[:, None])


@triton.jit
def _glu_kernel(y_ptr, out_ptr, M, N,
                BM: tl.constexpr, BN: tl.constexpr):
    # out = y[:, :N//2] * sigmoid(y[:, N//2:])
    # y: (M, N), out: (M, N//2)
    half_n = N // 2
    pid = tl.program_id(0)
    num_n_blocks = half_n // BN
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_offsets = m_start + tl.arange(0, BM)
    n_offsets = n_start + tl.arange(0, BN)
    m_mask = m_offsets < M

    # load first half: y[:, n_start : n_start+BN]
    a = tl.load(y_ptr + m_offsets[:, None] * N + n_offsets[None, :],
                mask=m_mask[:, None], other=0.0)
    # load second half: y[:, N//2 + n_start : N//2 + n_start+BN]
    b = tl.load(y_ptr + m_offsets[:, None] * N + (half_n + n_offsets)[None, :],
                mask=m_mask[:, None], other=0.0)

    result = a * tl.sigmoid(b)
    tl.store(out_ptr + m_offsets[:, None] * half_n + n_offsets[None, :],
             result, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        M = x.shape[0]
        N = self.in_features
        w = self.dense.weight  # (N, N)
        b = self.dense.bias    # (N,)

        y = torch.empty((M, N), device=x.device, dtype=torch.float32)
        out = torch.empty((M, N // 2), device=x.device, dtype=x.dtype)

        BM1, BN1, BK1 = 64, 64, 32
        grid1 = (M // BM1 * (N // BN1),)
        _sin_linear_kernel[grid1](x, w, b, y, M, N,
                                  BM=BM1, BN=BN1, BK=BK1)

        BM2, BN2 = 64, 64
        grid2 = (M // BM2 * ((N // 2) // BN2),)
        _glu_kernel[grid2](y, out, M, N,
                           BM=BM2, BN=BN2)

        return out
