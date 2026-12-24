import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x1_ptr, x2_ptr, w1_ptr, w2_ptr, b1_ptr, b2_ptr, out_ptr,
    M, N, K,
    BI: tl.constexpr, BJ: tl.constexpr, BK: tl.constexpr
):
    # x1: [M, K], x2: [M, K]
    # w1: [N, K], w2: [N, K], b1: [N], b2: [N]
    # out: [M, N, N]
    # out[b, i, j] = relu((x1[b] @ w1[i,:] + b1[i]) * (x2[b] @ w2[j,:] + b2[j]))
    #
    # Grid: (M, N/BI, N/BJ)
    # Each program: one batch element b, computes [BI, BJ] tile of output

    b = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)

    i_offsets = pid_i * BI + tl.arange(0, BI)
    j_offsets = pid_j * BJ + tl.arange(0, BJ)

    # Load x1[b, :] and x2[b, :] in tiles
    # Compute x1_t[i] = sum_k x1[b,k] * w1[i,k] + b1[i] for i in i_offsets
    # Compute x2_t[j] = sum_k x2[b,k] * w2[j,k] + b2[j] for j in j_offsets

    # x1_t: [BI]
    x1_t = tl.zeros((BI,), dtype=tl.float32)
    for k in range(0, K, BK):
        k_offsets = k + tl.arange(0, BK)
        x1_vec = tl.load(x1_ptr + b * K + k_offsets)  # [BK]
        w1_tile = tl.load(w1_ptr + i_offsets[:, None] * K + k_offsets[None, :])  # [BI, BK]
        x1_t += tl.sum(x1_vec[None, :] * w1_tile, axis=1)  # [BI]

    b1_tile = tl.load(b1_ptr + i_offsets)
    x1_t += b1_tile

    # x2_t: [BJ]
    x2_t = tl.zeros((BJ,), dtype=tl.float32)
    for k in range(0, K, BK):
        k_offsets = k + tl.arange(0, BK)
        x2_vec = tl.load(x2_ptr + b * K + k_offsets)  # [BK]
        w2_tile = tl.load(w2_ptr + j_offsets[:, None] * K + k_offsets[None, :])  # [BJ, BK]
        x2_t += tl.sum(x2_vec[None, :] * w2_tile, axis=1)  # [BJ]

    b2_tile = tl.load(b2_ptr + j_offsets)
    x2_t += b2_tile

    # out[b, i, j] = relu(x1_t[i] * x2_t[j])
    result = tl.maximum(x1_t[:, None] * x2_t[None, :], 0.0)  # [BI, BJ]

    out_offset = out_ptr + b * N * N + i_offsets[:, None] * N + j_offsets[None, :]
    tl.store(out_offset, result)


class ModelNew(nn.Module):
    def __init__(self, einsum_equation, in_features1, in_features2, out_features):
        super().__init__()
        self.conv1 = nn.Linear(in_features1, out_features)
        self.conv2 = nn.Linear(in_features2, out_features)
        self.relu = nn.ReLU()
        self._out_features = out_features

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M = x1.shape[0]
        N = self._out_features
        K = x1.shape[1]

        out = torch.empty((M, N, N), device=x1.device, dtype=torch.float32)

        BI = 32
        BJ = 32
        BK = 64
        grid = (M, N // BI, N // BJ)
        _fused_kernel[grid](
            x1, x2, self.conv1.weight, self.conv2.weight,
            self.conv1.bias, self.conv2.bias, out,
            M, N, K, BI=BI, BJ=BJ, BK=BK
        )

        return out
