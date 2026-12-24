import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_linear_glu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                            M, N,
                            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # x: (M, N) input, w: (N, N) weight, b: (N,) bias
    # y = sin(x) @ w.T + b  -> (M, N), then GLU: split into two halves
    pid = tl.program_id(0)
    num_n_blocks = N // BN
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BM
    n_start = pid_n * BN

    # Compute y = sin(x) @ w.T + b for this tile
    # x tile: (BM, BK), w tile: (BK, BN)
    m_offsets = m_start + tl.arange(0, BM)
    n_offsets = n_start + tl.arange(0, BN)
    m_mask = m_offsets < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, N, BK):
        k_offsets = k_start + tl.arange(0, BK)
        # load x tile: (BM, BK)
        x_tile = tl.load(x_ptr + m_offsets[:, None] * N + k_offsets[None, :],
                         mask=m_mask[:, None], other=0.0)
        x_tile = tl.sin(x_tile)
        # load w tile: w is (N, N), we need w[k, n] -> (BK, BN)
        w_tile = tl.load(w_ptr + k_offsets[:, None] * N + n_offsets[None, :])
        acc += tl.dot(x_tile, w_tile)

    # add bias
    bias = tl.load(b_ptr + n_offsets)
    acc += bias[None, :]

    # GLU: y has N columns, split into first half and second half
    # out = y[:, :N//2] * sigmoid(y[:, N//2:])
    # This tile covers columns [n_start, n_start+BN)
    # We need both y[:, n] and y[:, n + N//2] (or y[:, n - N//2])
    # Since GLU output has N//2 columns, we only compute for first half columns
    half_n = N // 2
    if n_start < half_n:
        # This tile is in the first half: out[:, n] = y[:, n] * sigmoid(y[:, n + half_n])
        # Need to load the second half values: y[:, n + half_n]
        # Compute y for the second half tile as well
        n2_offsets = n_start + half_n + tl.arange(0, BN)
        acc2 = tl.zeros((BM, BN), dtype=tl.float32)
        for k_start in range(0, N, BK):
            k_offsets = k_start + tl.arange(0, BK)
            x_tile = tl.load(x_ptr + m_offsets[:, None] * N + k_offsets[None, :],
                             mask=m_mask[:, None], other=0.0)
            x_tile = tl.sin(x_tile)
            w_tile2 = tl.load(w_ptr + k_offsets[:, None] * N + n2_offsets[None, :])
            acc2 += tl.dot(x_tile, w_tile2)
        bias2 = tl.load(b_ptr + n2_offsets)
        acc2 += bias2[None, :]
        result = acc * tl.sigmoid(acc2)
        tl.store(out_ptr + m_offsets[:, None] * half_n + n_offsets[None, :],
                 result, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        # x: (M, N), N = in_features
        M = x.shape[0]
        N = self.in_features
        w = self.dense.weight  # (N, N)
        b = self.dense.bias    # (N,)

        out = torch.empty((M, N // 2), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 32
        BK = 32
        num_n_blocks = (N // 2) // BN  # only first half needs output
        grid = (M // BM * num_n_blocks,)

        _sin_linear_glu_kernel[grid](
            x, w, b, out, M, N,
            BM=BM, BN=BN, BK=BK,
        )
        return out
