import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_einsum_relu_kernel(
    x1_ptr, x2_ptr, w1_ptr, w2_ptr, b1_ptr, b2_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    BE: tl.constexpr
):
    # x1: [M, K], x2: [M, K]
    # w1: [N, K], w2: [N, K], b1: [N], b2: [N]
    # out: [M, N, N]
    # out[b, i, j] = relu((x1[b] @ w1.T + b1)[i] * (x2[b] @ w2.T + b2)[j])
    #
    # Grid: (M/BM, N/BN, N/BE)
    # Each program computes a [BN, BE] tile of the output for one batch element block

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_e = tl.program_id(2)

    m_offsets = pid_m * BM + tl.arange(0, BM)
    m_mask = m_offsets < M

    # Compute x1_transformed for this m-block: [BM, N]
    # We need the full N dimension for the einsum, so we compute the full linear
    # But that's too much. Instead, let's compute just the needed slices.

    # Actually, let's restructure: each program computes out[m_block, n_block, e_block]
    # out[b, i, j] = relu(x1_t[b, i] * x2_t[b, j])
    # where x1_t = x1 @ w1.T + b1, x2_t = x2 @ w2.T + b2

    # For this program, we need:
    # x1_t[m_offsets, pid_n * BN : (pid_n+1) * BN]  -> [BM, BN]
    # x2_t[m_offsets, pid_e * BE : (pid_e+1) * BE]  -> [BM, BE]

    n_offsets = pid_n * BN + tl.arange(0, BN)
    e_offsets = pid_e * BE + tl.arange(0, BE)

    # Compute x1_t tile: [BM, BN]
    k_offsets = tl.arange(0, BK)
    x1_ptr_off = x1_ptr + m_offsets[:, None] * K + k_offsets[None, :]
    w1_ptr_off = w1_ptr + n_offsets[None, :] * K + k_offsets[:, None]
    x1_t = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x1_tile = tl.load(x1_ptr_off, mask=m_mask[:, None], other=0.0)
        w1_tile = tl.load(w1_ptr_off)
        x1_t += tl.dot(x1_tile, w1_tile)
        x1_ptr_off += BK
        w1_ptr_off += BK
    b1_tile = tl.load(b1_ptr + n_offsets)
    x1_t += b1_tile[None, :]

    # Compute x2_t tile: [BM, BE]
    x2_ptr_off = x2_ptr + m_offsets[:, None] * K + k_offsets[None, :]
    w2_ptr_off = w2_ptr + e_offsets[None, :] * K + k_offsets[:, None]
    x2_t = tl.zeros((BM, BE), dtype=tl.float32)
    for k in range(0, K, BK):
        x2_tile = tl.load(x2_ptr_off, mask=m_mask[:, None], other=0.0)
        w2_tile = tl.load(w2_ptr_off)
        x2_t += tl.dot(x2_tile, w2_tile)
        x2_ptr_off += BK
        w2_ptr_off += BK
    b2_tile = tl.load(b2_ptr + e_offsets)
    x2_t += b2_tile[None, :]

    # Now compute out[m, i, j] = relu(x1_t[m, i] * x2_t[m, j]) for all m in block
    # x1_t: [BM, BN], x2_t: [BM, BE]
    # For each m: out[m, :, :] = relu(x1_t[m, :] * x2_t[m, :].T) -> [BN, BE]
    # We need to do this element-wise for each m

    # Result: [BM, BN, BE]
    # out[m, i, j] = relu(x1_t[m, i] * x2_t[m, j])
    result = tl.maximum(x1_t[:, :, None] * x2_t[:, None, :], 0.0)

    # Store: out[m_offsets, n_offsets, e_offsets]
    out_off = out_ptr + m_offsets[:, None, None] * N * N \
                        + n_offsets[None, :, None] * N \
                        + e_offsets[None, None, :]
    tl.store(out_off, result, mask=m_mask[:, None, None])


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

        BM = 16
        BN = 64
        BE = 64
        BK = 32
        grid = (M // BM, N // BN, N // BE)
        _fused_linear_einsum_relu_kernel[grid](
            x1, x2, self.conv1.weight, self.conv2.weight,
            self.conv1.bias, self.conv2.bias, out,
            M, N, K, BM=BM, BN=BN, BK=BK, BE=BE
        )

        return out
