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
    result = tl.logical_or(x > 0, x < 1).to(tl.float32)
    tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _linear_kernel(masked_ptr, weight_ptr, bias_ptr, out_ptr,
                   in_features, out_features,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < 16
    n_mask = offs_n < out_features
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, in_features, BK):
        offs_k = k_start + tl.arange(0, BK)
        k_mask = offs_k < in_features
        a = tl.load(masked_ptr + offs_m[:, None] * in_features + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(weight_ptr + offs_n[None, :] * in_features + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    result = acc + bias[None, :]
    tl.store(out_ptr + offs_m[:, None] * out_features + offs_n[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        masked = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid_or = (triton.cdiv(n_elements, BLOCK),)
        _logical_or_kernel[(grid_or,)](x, masked, n_elements, BLOCK=BLOCK)
        out = torch.empty((16, self.out_features), dtype=torch.float32, device=x.device)
        grid_lin = (triton.cdiv(16, 16), triton.cdiv(self.out_features, 64))
        _linear_kernel[grid_lin](masked, self.linear.weight, self.bias, out,
                                 self.in_features, self.out_features,
                                 BM=16, BN=64, BK=64)
        return out
