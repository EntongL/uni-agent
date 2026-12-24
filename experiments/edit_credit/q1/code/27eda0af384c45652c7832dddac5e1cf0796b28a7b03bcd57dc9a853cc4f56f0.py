import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_gemm_glu_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                          M, N,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # x: [M, N] input, w: [N, N] weight (nn.Linear weight), bias: [N]
    # y = sin(x) @ w.T + bias  -> [M, 2N]
    # GLU: result = y[:, :N] * sigmoid(y[:, N:])  -> [M, N]
    pid = tl.program_id(0)
    num_n_blocks = N // BN
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BM
    n_start = pid_n * BN

    # compute y_left = sin(x) @ w_left.T  and y_right = sin(x) @ w_right.T
    # w is [N, N]; for nn.Linear, out = x @ w.T
    # y has 2N columns: first N from w rows [0:N], next N from w rows [N:2N]
    # But w is only [N, N] here since in_features == out_features for the linear
    # Wait: nn.Linear(in_features, in_features) has weight [in_features, in_features]
    # GLU splits the output in half, so we need output dim = 2 * in_features
    # But the reference has nn.Linear(in_features, in_features) which gives [M, N]
    # then GLU splits into [M, N/2]
    # So N here is in_features, and GLU output is [M, N/2]

    # Actually let me re-read: nn.Linear(128, 128) gives output [64, 128]
    # GLU splits last dim in half: [64, 64]
    # So we need to compute y = sin(x) @ w.T + bias, shape [M, N]
    # then output = y[:, :N//2] * sigmoid(y[:, N//2:])

    # For this kernel, each block computes a [BM, BN] tile of the final output
    # Final output has N//2 columns
    # We need y[:, n] and y[:, n + N//2] for n in [0, N//2)

    N_half = N // 2

    # Load sin(x) tile: [BM, BK]
    # We need to compute two dot products:
    # y_left[:, j] = sum_k sin(x[:, k]) * w[j, k]  for j in [n_start, n_start+BN)
    # y_right[:, j] = sum_k sin(x[:, k]) * w[j + N_half, k]  for j in [n_start, n_start+BN)

    acc_left = tl.zeros((BM, BN), dtype=tl.float32)
    acc_right = tl.zeros((BM, BN), dtype=tl.float32)

    for k_start in range(0, N, BK):
        k_offsets = k_start + tl.arange(0, BK)
        m_offsets = m_start + tl.arange(0, BM)

        # Load x tile and compute sin
        x_tile = tl.load(x_ptr + m_offsets[:, None] * N + k_offsets[None, :])
        sin_x = tl.sin(x_tile)

        # Load w tiles: w[j, k] for j in left and right halves
        # w is [N, N], row-major: w[j, k] is at w_ptr + j * N + k
        n_offsets_left = n_start + tl.arange(0, BN)
        n_offsets_right = n_start + N_half + tl.arange(0, BN)

        w_left = tl.load(w_ptr + n_offsets_left[:, None] * N + k_offsets[None, :])
        w_right = tl.load(w_ptr + n_offsets_right[:, None] * N + k_offsets[None, :])

        acc_left += tl.dot(sin_x, tl.trans(w_left))
        acc_right += tl.dot(sin_x, tl.trans(w_right))

    # Add bias
    n_offsets_left = n_start + tl.arange(0, BN)
    n_offsets_right = n_start + N_half + tl.arange(0, BN)
    bias_left = tl.load(bias_ptr + n_offsets_left)
    bias_right = tl.load(bias_ptr + n_offsets_right)

    y_left = acc_left + bias_left[None, :]
    y_right = acc_right + bias_right[None, :]

    # GLU: output = y_left * sigmoid(y_right)
    result = y_left * tl.sigmoid(y_right)

    # Store result: [M, N_half]
    m_offsets = m_start + tl.arange(0, BM)
    tl.store(out_ptr + m_offsets[:, None] * N_half + n_offsets_left[None, :], result)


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

        BM = 16
        BN = 16
        BK = 16

        num_n_blocks = N_half // BN
        grid = (M // BM * num_n_blocks,)

        _sin_gemm_glu_kernel[grid](
            x, self.dense.weight, self.dense.bias, out,
            M, N,
            BM=BM, BN=BN, BK=BK,
        )
        return out
