import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_triu_bias_kernel(
    X, BIAS, OUT,
    M, N,          # spatial dims (rows, cols) per batch slice
    BH,            # batch size
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    b = tl.program_id(0)
    ii = tl.arange(0, BLOCK_I)
    jj = tl.arange(0, BLOCK_J)

    base = b * M * N
    row_ptr = base + ii[:, None] * N + jj[None, :]
    in_bounds = (ii[:, None] < M) & (jj[None, :] < N)

    x = tl.load(X + row_ptr, mask=in_bounds, other=0.0)
    x = tl.clamp(x, 0.0, 1.0)

    # triu: keep where col >= row (jj >= ii), zero lower triangle
    triu_mask = jj[None, :] >= ii[:, None]
    x = tl.where(triu_mask & in_bounds, x, 0.0)

    bias_ptr = ii[:, None] * N + jj[None, :]
    bias = tl.load(BIAS + bias_ptr, mask=in_bounds, other=0.0)

    res = x + bias
    tl.store(OUT + row_ptr, res, mask=in_bounds)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        BH, M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_I = triton.next_power_of_2(M)
        BLOCK_J = triton.next_power_of_2(N)
        grid = (BH,)
        _clamp_triu_bias_kernel[grid](
            x, self.bias, out,
            M, N, BH,
            BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J,
        )
        return out
