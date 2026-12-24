import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_hardsigmoid_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    mean = tl.sum(x) / N
    diff = x - mean
    var = tl.sum(diff * diff) / N
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + cols, mask=mask, other=1.0)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0)
    y = diff * rstd * w + b
    # hardsigmoid: clamp(0.2*x + 0.5, 0, 1)
    y = tl.minimum(tl.maximum(0.2 * y + 0.5, 0.0), 1.0)
    tl.store(out_ptr + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        if isinstance(normalized_shape, (list, tuple)):
            normalized_shape = tuple(normalized_shape)
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N = 1
        for s in self.normalized_shape:
            N *= s
        rows = x.numel() // N
        BLOCK = triton.next_power_of_2(N)
        _layernorm_hardsigmoid_kernel[(rows,)](
            x, self.weight, self.bias, out,
            N, self.eps,
            BLOCK=BLOCK,
        )
        return out
