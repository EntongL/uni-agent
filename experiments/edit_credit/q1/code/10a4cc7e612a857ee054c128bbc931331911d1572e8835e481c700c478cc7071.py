import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    y_ptr,
    eps,
    N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    base = row * N
    x = tl.load(x_ptr + base + offs).to(tl.float32)
    mean = tl.sum(x, 0) / N
    xc = x - mean
    var = tl.sum(xc * xc, 0) / N
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + offs).to(tl.float32)
    b = tl.load(bias_ptr + offs).to(tl.float32)
    y = xc * rstd * w + b
    tl.store(y_ptr + base + offs, y)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.normalized_shape = tuple(normalized_shape)
        self.layer_norm = nn.LayerNorm(self.normalized_shape)

    def forward(self, x):
        x32 = x.float()
        w = self.layer_norm.weight
        b = self.layer_norm.bias
        eps = self.layer_norm.eps
        B, N = x32.shape
        y = torch.empty((B, N), device=x32.device, dtype=torch.float32)
        _layernorm_kernel[(B,)](x32, w, b, y, eps, N)
        # Per-row product over dim=1 in fp64, identical op order to torch.prod.
        cum = torch.cumprod(y.double(), dim=1)
        out = cum[:, -1:]
        return out
