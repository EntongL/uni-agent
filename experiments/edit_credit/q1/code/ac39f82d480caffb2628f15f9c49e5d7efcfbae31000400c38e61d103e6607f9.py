import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # x: [M, K], w: [N, K], b: [N], out: [M, N]
    pid = tl.program_id(0)
    num_n_blocks = N // BN
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_offsets = pid_m * BM + tl.arange(0, BM)
    n_offsets = pid_n * BN + tl.arange(0, BN)
    m_mask = m_offsets < M

    # Load x tile: [BM, BK]
    k_offsets = tl.arange(0, BK)
    x_ptr_offset = x_ptr + m_offsets[:, None] * K + k_offsets[None, :]
    w_ptr_offset = w_ptr + n_offsets[None, :] * K + k_offsets[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x_tile = tl.load(x_ptr_offset, mask=m_mask[:, None], other=0.0)
        w_tile = tl.load(w_ptr_offset)
        acc += tl.dot(x_tile, w_tile)
        x_ptr_offset += BK
        w_ptr_offset += BK

    # Add bias
    b_tile = tl.load(b_ptr + n_offsets)
    acc += b_tile[None, :]

    # Store
    out_ptr_offset = out_ptr + m_offsets[:, None] * N + n_offsets[None, :]
    tl.store(out_ptr_offset, acc, mask=m_mask[:, None])


@triton.jit
def _einsum_relu_kernel(x1_ptr, x2_ptr, out_ptr,
                         N,
                         BN: tl.constexpr):
    # x1: [B, N], x2: [B, N], out: [B, N, N]
    # out[b, i, j] = relu(x1[b, i] * x2[b, j])
    pid = tl.program_id(0)
    # Grid: (B * N/BN, N/BN)
    # pid encodes (b, i_block, j_block)
    num_j_blocks = N // BN
    num_i_blocks = N // BN

    pid_j = pid % num_j_blocks
    pid_i = (pid // num_j_blocks) % num_i_blocks
    b = pid // (num_j_blocks * num_i_blocks)

    i_offsets = pid_i * BN + tl.arange(0, BN)
    j_offsets = pid_j * BN + tl.arange(0, BN)

    x1_tile = tl.load(x1_ptr + b * N + i_offsets)  # [BN]
    x2_tile = tl.load(x2_ptr + b * N + j_offsets)  # [BN]

    # outer product: [BN, BN]
    result = x1_tile[:, None] * x2_tile[None, :]
    result = tl.maximum(result, 0.0)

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
        K1 = x1.shape[1]
        K2 = x2.shape[1]

        # Linear transforms
        x1_out = torch.empty((M, N), device=x1.device, dtype=torch.float32)
        x2_out = torch.empty((M, N), device=x2.device, dtype=torch.float32)

        BM = 16
        BN = 32
        BK = 32
        grid1 = ((M // BM) * (N // BN),)
        _linear_kernel[grid1](x1, self.conv1.weight, self.conv1.bias, x1_out,
                              M, N, K1, BM=BM, BN=BN, BK=BK)

        grid2 = ((M // BM) * (N // BN),)
        _linear_kernel[grid2](x2, self.conv2.weight, self.conv2.bias, x2_out,
                              M, N, K2, BM=BM, BN=BN, BK=BK)

        # Einsum + ReLU: out[b,i,j] = relu(x1_out[b,i] * x2_out[b,j])
        out = torch.empty((M, N, N), device=x1.device, dtype=torch.float32)
        BN_einsum = 32
        num_i_blocks = N // BN_einsum
        num_j_blocks = N // BN_einsum
        grid3 = (M * num_i_blocks * num_j_blocks,)
        _einsum_relu_kernel[grid3](x1_out, x2_out, out, N, BN=BN_einsum)

        return out
