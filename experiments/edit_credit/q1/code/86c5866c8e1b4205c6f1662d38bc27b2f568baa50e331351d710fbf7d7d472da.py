import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_pow_abs_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    num_rows,
    n: tl.constexpr,
    eps,
):
    row = tl.program_id(0)
    offs = tl.arange(0, n)
    x = tl.load(x_ptr + row * n + offs)
    mean = tl.sum(x) / n
    centered = x - mean
    var = tl.sum(centered * centered) / n
    inv = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + offs)
    b = tl.load(bias_ptr + offs)
    y = centered * inv * w + b
    out = y * y
    tl.store(out_ptr + row * n + offs, out)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = self.normalized_shape
        num_rows = x.shape[0]
        _layernorm_pow_abs_kernel[(num_rows,)](
            x,
            self.weight,
            self.bias,
            out,
            num_rows,
            n,
            self.eps,
            num_warps=4,
        )
        return out
