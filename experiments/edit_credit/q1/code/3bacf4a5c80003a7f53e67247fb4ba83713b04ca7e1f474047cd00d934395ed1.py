import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_abs_layernorm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    num_rows,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / N
    xmean = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xmean * xmean, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0)
    y = xmean * rstd * w + b
    out = y * y
    tl.store(out_ptr + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.normalized_shape
        x2d = x.reshape(-1, N)
        num_rows = x2d.shape[0]
        BLOCK_N = triton.next_power_of_2(N)
        _pow_abs_layernorm_kernel[(num_rows, 1)](
            x2d,
            self.weight,
            self.bias,
            out,
            num_rows,
            N,
            self.eps,
            BLOCK_N=BLOCK_N,
        )
        return out
