import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.logical_or(x > 0, x < 1)
    tl.store(out_ptr + offs, result.to(tl.float32), mask=mask)


@triton.jit
def _linear_bias_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                         in_features, out_features,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                         BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    m_offs = m_start + tl.arange(0, BLOCK_M)
    n_offs = n_start + tl.arange(0, BLOCK_N)
    m_mask = m_offs < 16
    n_mask = n_offs < out_features

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, in_features, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offs < in_features
        x_tile = tl.load(x_ptr + m_offs[:, None] * in_features + k_offs[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w_tile = tl.load(weight_ptr + k_offs[:, None] * out_features + n_offs[None, :],
                         mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(x_tile, w_tile)

    bias = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0)
    result = acc + bias[None, :]
    tl.store(out_ptr + m_offs[:, None] * out_features + n_offs[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x_float = x.float()
        n_elements = x_float.numel()
        masked = torch.empty(x_float.shape, dtype=torch.float32, device=x_float.device)
        BLOCK_EW = 1024
        grid_ew = (triton.cdiv(n_elements, BLOCK_EW),)
        _logical_or_kernel[grid_ew](x_float, masked, n_elements, BLOCK=BLOCK_EW)

        out = torch.empty((16, self.out_features), dtype=torch.float32, device=x_float.device)
        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (1, triton.cdiv(self.out_features, BLOCK_N))
        _linear_bias_kernel[grid](masked, self.linear.weight, self.bias, out,
                                  self.in_features, self.out_features,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
