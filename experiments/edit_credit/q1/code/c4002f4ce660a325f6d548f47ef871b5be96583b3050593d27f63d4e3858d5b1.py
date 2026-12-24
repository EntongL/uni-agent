import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_bias_kernel(
    Y_ptr, BIAS_ptr, OUT_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    col_tile = tl.program_id(1)

    offs_n = col_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N

    base = row * N
    y = tl.load(Y_ptr + base + offs_n, mask=mask, other=0.0)
    y = y.to(tl.float32)

    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2 = 1.4142135623730951
    cdf = 0.5 * (1.0 + tl.math.erf(y / sqrt2))
    y = y * cdf

    bias = tl.load(BIAS_ptr + offs_n, mask=mask, other=0.0)
    y = y + bias.to(tl.float32)

    tl.store(OUT_ptr + base + offs_n, y.to(OUT_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        W = self.linear.weight
        N = W.shape[0]
        lin_bias = self.linear.bias

        # Linear via torch matmul (same dtype path as reference); GELU+bias fused in Triton.
        y = torch.matmul(x, W.t())
        if lin_bias is not None:
            y = y + lin_bias

        out = torch.empty_like(y)
        BLOCK_N = 32
        grid = (M, triton.cdiv(N, BLOCK_N))
        _gelu_bias_kernel[grid](y, self.bias, out, N, BLOCK_N=BLOCK_N)
        return out
