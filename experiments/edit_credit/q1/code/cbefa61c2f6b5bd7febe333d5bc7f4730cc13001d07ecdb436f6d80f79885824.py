import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_floor_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    mean = tl.sum(x) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff) / N
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + offs, mask=mask, other=1.0)
    b = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    y = (x - mean) * rstd * w + b
    y = tl.floor(y)
    tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            n = normalized_shape[-1]
        else:
            n = normalized_shape
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.n = n
        self.weight = nn.Parameter(torch.ones(n))
        self.bias = nn.Parameter(torch.zeros(n))

    def forward(self, x):
        out = torch.empty_like(x)
        n = self.n
        BLOCK = triton.next_power_of_2(n)
        grid = (x.shape[0],)
        _layernorm_floor_kernel[grid](
            x, self.weight, self.bias, out,
            n, self.eps,
            BLOCK=BLOCK,
        )
        return out
