import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_prod_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    eps,
    N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    row_start = row * N
    x = tl.load(x_ptr + row_start + offs).to(tl.float32)
    mean = tl.sum(x, 0) / N
    xc = x - mean
    var = tl.sum(xc * xc, 0) / N
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + offs).to(tl.float32)
    b = tl.load(bias_ptr + offs).to(tl.float32)
    y = xc * rstd * w + b
    p = tl.exp(tl.sum(tl.math.log(y), 0))
    tl.store(out_ptr + row, p)


def _layernorm_prod(x, weight, bias, eps):
    B, N = x.shape
    out = torch.empty((B, 1), device=x.device, dtype=x.dtype)
    _layernorm_prod_kernel[(B,)](x, weight, bias, out, eps, N)
    return out


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.normalized_shape = tuple(normalized_shape)
        self.layer_norm = nn.LayerNorm(self.normalized_shape)

    def forward(self, x):
        w = self.layer_norm.weight
        b = self.layer_norm.bias
        eps = self.layer_norm.eps
        return _layernorm_prod(x, w, b, eps)
