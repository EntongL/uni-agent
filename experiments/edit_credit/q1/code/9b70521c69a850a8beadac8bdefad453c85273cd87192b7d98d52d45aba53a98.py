import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_sin_linear_glu_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                                  M, N,
                                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # x: [M, N], w: [N, N] (nn.Linear weight), bias: [N]
    # Computes: y = sin(x) @ w.T + bias, then out = y[:, :N//2] * sigmoid(y[:, N//2:])
    # out: [M, N//2]
    N_half = N // 2
    pid = tl.program_id(0)
    num_n_blocks = N_half // BN
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_offsets = m_start + tl.arange(0, BM)
    n_left_offsets = n_start + tl.arange(0, BN)
    n_right_offsets = n_start + N_half + tl.arange(0, BN)

    acc_left = tl.zeros((BM, BN), dtype=tl.float32)
    acc_right = tl.zeros((BM, BN), dtype=tl.float32)

    for k_start in range(0, N, BK):
        k_offsets = k_start + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + m_offsets[:, None] * N + k_offsets[None, :])
        sin_x = tl.sin(x_tile)
        w_left_tile = tl.load(w_ptr + n_left_offsets[:, None] * N + k_offsets[None, :])
        w_right_tile = tl.load(w_ptr + n_right_offsets[:, None] * N + k_offsets[None, :])
        acc_left += tl.dot(sin_x, tl.trans(w_left_tile))
        acc_right += tl.dot(sin_x, tl.trans(w_right_tile))

    bias_left = tl.load(bias_ptr + n_left_offsets)
    bias_right = tl.load(bias_ptr + n_right_offsets)

    y_left = acc_left + bias_left[None, :]
    y_right = acc_right + bias_right[None, :]

    result = y_left * tl.sigmoid(y_right)
    tl.store(out_ptr + m_offsets[:, None] * N_half + n_left_offsets[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.dense = nn.Linear(in_features, in_features)
        self._in_features = in_features

    def forward(self, x):
        N = self._in_features
        M = x.shape[0]
        N_half = N // 2

        out = torch.empty((M, N_half), device=x.device, dtype=x.dtype)

        BM, BN, BK = 32, 32, 32
        grid = (M // BM * (N_half // BN),)
        _fused_sin_linear_glu_kernel[grid](
            x, self.dense.weight, self.dense.bias, out,
            M, N,
            BM=BM, BN=BN, BK=BK,
        )
        return out
