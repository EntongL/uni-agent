import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_silu_bias_kernel(
    x_ptr,          # *f32, shape [M, N] row-major
    bias_ptr,       # *f32, shape [N]
    out_ptr,        # *f32, shape [M, N]
    M, N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask)
    cs = tl.cumsum(x, axis=0)
    # silu(x) = x * sigmoid(x)
    silu = cs * tl.sigmoid(cs)
    bias = tl.load(bias_ptr + cols, mask=mask)
    res = silu + bias
    tl.store(out_ptr + row * N + cols, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, dim, bias_shape):
        super().__init__()
        self.dim = dim
        self.cumsum_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _cumsum_silu_bias_kernel[(M,)](
            x, self.cumsum_bias, out, M, N, BLOCK_N=BLOCK_N
        )
        return out
