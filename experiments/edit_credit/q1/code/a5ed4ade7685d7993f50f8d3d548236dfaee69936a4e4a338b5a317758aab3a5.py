import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_matmul_mul_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                             batch_size, in_features, out_features,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(out_features, BLOCK_N)
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = m_offsets < batch_size
    n_mask = n_offsets < out_features

    # x is (batch, in_features); weight is (out_features, in_features)
    # Compute x @ weight.t() -> (batch, out_features)
    # in_features is small (3), use element-wise approach
    k_offsets = tl.arange(0, 4)  # pad in_features=3 to 4
    k_mask = k_offsets < in_features

    # Load x: (BLOCK_M, 4)
    x_ptrs = x_ptr + m_offsets[:, None] * in_features + k_offsets[None, :]
    x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)

    # Load weight: (BLOCK_N, 4)
    w_ptrs = w_ptr + n_offsets[:, None] * in_features + k_offsets[None, :]
    w_tile = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)

    # result[m, n] = sum_k x[m, k] * w[n, k]
    result = tl.sum(x_tile[:, :, None] * w_tile[None, :, :], axis=1)

    # Apply triu: zero out where row_idx < col_idx
    triu_mask = m_offsets[:, None] >= n_offsets[None, :]
    result = tl.where(triu_mask, result, 0.0)

    # Apply bias: bias is (out_features,)
    bias = tl.load(bias_ptr + n_offsets, mask=n_mask, other=0.0)
    result = result * bias[None, :]

    # Store
    out_ptrs = out_ptr + m_offsets[:, None] * out_features + n_offsets[None, :]
    tl.store(out_ptrs, result, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 64
        grid = (x.shape[0] + BLOCK_M - 1) // BLOCK_M * (self.out_features + BLOCK_N - 1) // BLOCK_N
        _triu_matmul_mul_kernel[(grid,)](
            x, self.weight, self.bias, out,
            x.shape[0], self.in_features, self.out_features,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
