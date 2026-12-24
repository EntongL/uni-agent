import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(
    x_ptr,          # pointer to input, shape (M, N)
    weight_ptr,     # pointer to weight, shape (N,)
    bias_ptr,       # pointer to bias, shape (N,)
    out_ptr,        # pointer to output, shape (M, N)
    M, N,
    eps,
    BLOCK_SIZE_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE_N)
    mask = cols < N

    x_row = x_ptr + row * N
    x = tl.load(x_row + cols, mask=mask)

    mean = tl.sum(x, axis=0) / N
    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(weight_ptr + cols, mask=mask)
    b = tl.load(bias_ptr + cols, mask=mask)

    y = x_centered * rstd * w + b
    tl.store(out_ptr + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        N = self.normalized_shape[-1]
        self.weight = nn.Parameter(torch.ones(N))
        self.bias = nn.Parameter(torch.zeros(N))
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        M_total, N = x.shape[0], self.normalized_shape[-1]
        out = torch.empty_like(x)
        BLOCK_SIZE_N = triton.next_power_of_2(N)
        _layer_norm_kernel[(M_total,)](
            x, self.weight, self.bias, out,
            M_total, N, self.eps,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
        )
        return out
