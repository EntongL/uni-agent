import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_linear_glu_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                            M, N,
                            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)

    m_start = pid_m * BM
    m_idx = m_start + tl.arange(0, BM)
    m_mask = m_idx < M

    # We need to compute the full linear output (N cols) then apply GLU.
    # GLU: out[m, i] = lin[m, i] * sigmoid(lin[m, i + N/2]) for i in [0, N/2)
    # So we need lin[:, 0:N/2] and lin[:, N/2:N].
    # Compute both halves in one kernel.
    half = N // 2

    # Compute lin_a = x_sin @ W_a^T + bias_a  where W_a = weight[0:half, :]
    # Compute lin_b = x_sin @ W_b^T + bias_b  where W_b = weight[half:N, :]
    # Both are (BM, half)

    a_idx = tl.arange(0, half)  # column indices for first half
    b_idx = half + tl.arange(0, half)  # column indices for second half

    acc_a = tl.zeros((BM, half), dtype=tl.float32)
    acc_b = tl.zeros((BM, half), dtype=tl.float32)

    for k_start in range(0, N, BK):
        k_idx = k_start + tl.arange(0, BK)
        k_mask = k_idx < N
        # load x tile: (BM, BK)
        x_tile = tl.load(x_ptr + m_idx[:, None] * N + k_idx[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        x_sin = tl.sin(x_tile)
        # weight shape: (N, N), weight[out, in]
        # W_a tile: weight[a_idx, k_idx] -> (half, BK), transpose to (BK, half)
        w_a = tl.load(weight_ptr + a_idx[None, :] * N + k_idx[:, None],
                      mask=k_mask[:, None], other=0.0)
        # W_b tile: weight[b_idx, k_idx] -> (half, BK), transpose to (BK, half)
        w_b = tl.load(weight_ptr + b_idx[None, :] * N + k_idx[:, None],
                      mask=k_mask[:, None], other=0.0)
        acc_a += tl.dot(x_sin, w_a)
        acc_b += tl.dot(x_sin, w_b)

    bias_a = tl.load(bias_ptr + a_idx)
    bias_b = tl.load(bias_ptr + b_idx)
    acc_a += bias_a[None, :]
    acc_b += bias_b[None, :]

    result = acc_a * tl.sigmoid(acc_b)
    tl.store(out_ptr + m_idx[:, None] * half + a_idx[None, :],
             result, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.dense = nn.Linear(in_features, in_features)
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        weight = self.dense.weight  # (N, N)
        bias = self.dense.bias      # (N,)
        M = x.shape[0]
        N = self.in_features
        out = torch.empty((M, N // 2), device=x.device, dtype=x.dtype)

        BM = 64
        BK = 32
        grid = (M // BM,)
        _sin_linear_glu_kernel[grid](
            x, weight, bias, out, M, N,
            BM=BM, BN=N, BK=BK,
            num_warps=4,
        )
        return out
