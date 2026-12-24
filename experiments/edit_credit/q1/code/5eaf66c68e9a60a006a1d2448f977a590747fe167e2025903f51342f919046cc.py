import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, Bias, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    rows = row * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = col * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(X + rows[:, None] * N + cols[None, :], mask=(rows < M)[:, None], other=0.0)
    any_val = tl.max(x, axis=1)
    bias = tl.load(Bias)
    y = any_val + bias
    # GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
    y = y * 0.5 * (1.0 + tl.math.erf(y * 0.7071067811865475))
    tl.store(Out + rows * N + 0, y, mask=rows < M)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        m, n = x.shape
        out = torch.empty(m, 1, device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        grid = (m // BLOCK_M, 1)
        _gelu_kernel[grid](x, self.bias, out, m, n, BLOCK_M=BLOCK_M, BLOCK_N=n)
        return out
