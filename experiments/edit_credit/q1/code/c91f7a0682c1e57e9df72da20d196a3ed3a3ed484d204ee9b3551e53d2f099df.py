import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x_ptr, mask_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    result = tl.where((x > 0) | (x < 1), 1.0, 0.0)
    tl.store(mask_ptr + row * N + cols, result, mask=mask)


@triton.jit
def _linear_bias_kernel(mask_ptr, weight_ptr, bias_ptr, out_ptr,
                         N, M, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    # out[batch, m] = sum_n mask[batch, n] * weight[m, n] + bias[m]
    row = tl.program_id(0)
    m_block = tl.program_id(1)
    m_cols = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_cols < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        n_cols = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_cols < N
        x = tl.load(mask_ptr + row * N + n_cols, mask=n_mask, other=0.0)
        w = tl.load(weight_ptr + m_cols[:, None] * N + n_cols[None, :],
                    mask=m_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.sum(w * x[None, :], axis=1)
    bias = tl.load(bias_ptr + m_cols, mask=m_mask, other=0.0)
    tl.store(out_ptr + row * M + m_cols, acc + bias, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        N = self.in_features
        M = self.out_features
        mask = torch.empty((batch, N), device=x.device, dtype=torch.float32)
        out = torch.empty((batch, M), device=x.device, dtype=torch.float32)

        _logical_or_kernel[(batch,)](x, mask, N, BLOCK=N)

        BLOCK_N = 128
        BLOCK_M = 64
        grid = (batch, (M + BLOCK_M - 1) // BLOCK_M)
        _linear_bias_kernel[grid](
            mask, self.linear.weight, self.bias, out,
            N, M, BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M,
        )
        return out
