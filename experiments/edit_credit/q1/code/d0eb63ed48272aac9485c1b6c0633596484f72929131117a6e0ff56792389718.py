import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_linear_kernel(x_ptr, w_ptr, bias_ptr, y_ptr,
                        M, N,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Compute y = sin(x) @ w.T + bias
    # x: [M, N], w: [N, N] (nn.Linear weight), bias: [N]
    # y: [M, N]
    pid = tl.program_id(0)
    num_n_blocks = N // BN
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_offsets = m_start + tl.arange(0, BM)
    n_offsets = n_start + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k_start in range(0, N, BK):
        k_offsets = k_start + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + m_offsets[:, None] * N + k_offsets[None, :])
        sin_x = tl.sin(x_tile)
        # w is [N, N], we need w[n, k] for n in n_offsets, k in k_offsets
        w_tile = tl.load(w_ptr + n_offsets[:, None] * N + k_offsets[None, :])
        acc += tl.dot(sin_x, tl.trans(w_tile))

    bias = tl.load(bias_ptr + n_offsets)
    y = acc + bias[None, :]

    tl.store(y_ptr + m_offsets[:, None] * N + n_offsets[None, :], y)


@triton.jit
def _glu_kernel(y_ptr, out_ptr, M, N,
                BM: tl.constexpr, BN: tl.constexpr):
    # y: [M, N], out: [M, N//2]
    # out = y[:, :N//2] * sigmoid(y[:, N//2:])
    N_half = N // 2
    pid = tl.program_id(0)
    num_n_blocks = N_half // BN
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_offsets = m_start + tl.arange(0, BM)
    n_offsets = n_start + tl.arange(0, BN)

    y_left = tl.load(y_ptr + m_offsets[:, None] * N + n_offsets[None, :])
    y_right = tl.load(y_ptr + m_offsets[:, None] * N + (N_half + n_offsets)[None, :])

    result = y_left * tl.sigmoid(y_right)
    tl.store(out_ptr + m_offsets[:, None] * N_half + n_offsets[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.dense = nn.Linear(in_features, in_features)
        self._in_features = in_features

    def forward(self, x):
        N = self._in_features
        M = x.shape[0]
        N_half = N // 2

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N_half), device=x.device, dtype=x.dtype)

        BM1, BN1, BK1 = 32, 32, 32
        grid1 = (M // BM1 * (N // BN1),)
        _sin_linear_kernel[grid1](
            x, self.dense.weight, self.dense.bias, y,
            M, N,
            BM=BM1, BN=BN1, BK=BK1,
        )

        BM2, BN2 = 32, 32
        grid2 = (M // BM2 * (N_half // BN2),)
        _glu_kernel[grid2](
            y, out, M, N,
            BM=BM2, BN=BN2,
        )
        return out
