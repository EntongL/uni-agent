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
    # GELU (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    r = 0.7071067811865476  # 1 / sqrt(2)
    y = 0.5 * val * (1.0 + tl.erf(val * r))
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
