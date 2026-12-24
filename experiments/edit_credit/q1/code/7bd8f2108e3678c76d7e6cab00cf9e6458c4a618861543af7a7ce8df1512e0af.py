import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_any_kernel(
    x_ptr,
    bias_ptr,
    out_ptr,
    M,          # number of rows
    N,          # number of columns (in_features)
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs_n = col * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x = tl.load(x_ptr + row * N + offs_n, mask=mask, other=0.0)
    # torch.any(x, dim=1): True if any element in the row is non-zero
    any_row = tl.sum((x != 0.0).to(tl.float32), axis=0) > 0.0
    b = tl.load(bias_ptr)
    val = tl.where(any_row, 1.0, 0.0) + b
    # GELU (tanh form): 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c = 0.7978845608028654  # sqrt(2 / pi)
    k = 0.044715
    z = c * (val + k * val * val * val)
    # tanh(z) = (1 - e^{-2z}) / (1 + e^{-2z})
    e = tl.exp(-2.0 * z)
    tanh_z = (1.0 - e) / (1.0 + e)
    y = 0.5 * val * (1.0 + tanh_z)
    tl.store(out_ptr + row + col, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 1), device=x.device, dtype=torch.float32)
        BLOCK_N = 256
        grid = (M, triton.cdiv(N, BLOCK_N))
        _gelu_any_kernel[grid](x, self.bias, out, M, N, BLOCK_N=BLOCK_N)
        return out
