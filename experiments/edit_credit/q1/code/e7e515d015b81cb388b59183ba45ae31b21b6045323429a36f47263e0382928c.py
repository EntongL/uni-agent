import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_layernorm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    N,
    eps,
    affine,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    src_row = N - 1 - row
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + src_row * N + cols, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / N
    x_centered = x - mean
    var = tl.sum(x_centered * x_centered, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = x_centered * rstd
    if affine:
        w = tl.load(weight_ptr + cols, mask=mask, other=1.0)
        b = tl.load(bias_ptr + cols, mask=mask, other=0.0)
        y = y * w + b
    tl.store(out_ptr + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalize_shape, eps, elementwise_affine):
        super().__init__()
        self.normalize_shape = normalize_shape
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.weight = nn.Parameter(torch.ones(normalize_shape))
        self.bias = nn.Parameter(torch.zeros(normalize_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[-1]
        num_rows = x.numel() // N
        BLOCK = triton.next_power_of_2(N)
        _flip_layernorm_kernel[(num_rows,)](
            x,
            self.weight,
            self.bias,
            out,
            N,
            self.eps,
            self.elementwise_affine,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
