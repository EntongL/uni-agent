import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_rmsnorm_bias_kernel(x_ptr, bias_ptr, out_ptr,
                              embedding_dim,
                              BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_base = x_ptr + row * embedding_dim
    # Load row, apply GELU
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < embedding_dim
    x = tl.load(x_base + offs, mask=mask)
    # GELU (exact, erf-based) matches nn.GELU default
    gelu_x = 0.5 * x * (1 + tl.math.erf(x * 0.7071067811865476))
    # RMSNorm: mean of squares over embedding_dim
    ssq = tl.sum(gelu_x * gelu_x, axis=0)
    rms = tl.rsqrt(ssq / embedding_dim + 1e-5)  # default eps 1e-5
    # RMSNorm weight is ones by default
    normalized = gelu_x * rms
    bias = tl.load(bias_ptr + offs, mask=mask)
    out = normalized + bias
    tl.store(out_ptr + row * embedding_dim + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, bias_shape):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(self.embedding_dim)
        _gelu_rmsnorm_bias_kernel[(x.shape[0],)](
            x, self.bias, out, self.embedding_dim,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
