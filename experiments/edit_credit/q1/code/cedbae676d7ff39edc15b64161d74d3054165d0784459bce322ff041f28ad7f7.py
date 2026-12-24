import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_silu_bias_kernel(X, BIAS, OUT,
                             M, N,
                             BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    cs = tl.cumsum(x, axis=0)
    # silu(x) = x * sigmoid(x)
    cs = cs * tl.sigmoid(cs)
    bias = tl.load(BIAS + cols, mask=mask, other=0.0)
    out = cs + bias
    tl.store(OUT + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, dim, bias_shape):
        super().__init__()
        self.dim = dim
        self.input_dim = input_dim
        self.cumsum_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        _cumsum_silu_bias_kernel[(M,)](x, self.cumsum_bias, out, M, N,
                                       BLOCK_N=BLOCK_N)
        return out
