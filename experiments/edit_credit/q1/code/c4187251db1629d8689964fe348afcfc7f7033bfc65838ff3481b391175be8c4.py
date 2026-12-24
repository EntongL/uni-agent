import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_silu_bias_kernel(X, BIAS, OUT,
                             N,
                             BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask)
    xcum = tl.cumsum(x, 0)
    # silu(z) = z * sigmoid(z) = z / (1 + exp(-z))
    xsilu = xcum / (1.0 + tl.exp(-xcum))
    bias = tl.load(BIAS + cols, mask=mask)
    out = xsilu + bias
    tl.store(OUT + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, dim, bias_shape):
        super().__init__()
        self.dim = dim
        self.input_dim = input_dim
        self.cumsum_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x2 = x.reshape(-1, self.input_dim)
        M, N = x2.shape
        OUT2 = torch.empty_like(x2)
        BLOCK_N = triton.next_power_of_2(N)
        _cumsum_silu_bias_kernel[(M,)](x2, self.cumsum_bias, OUT2, N, BLOCK_N=BLOCK_N)
        return OUT2.reshape(x.shape)
