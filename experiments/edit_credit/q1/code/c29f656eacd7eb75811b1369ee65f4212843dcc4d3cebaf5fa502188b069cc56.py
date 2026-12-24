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
    base = row * N

    # ---- LayerNorm over the last dim (vectorized, fp32) ----
    x = tl.load(x_ptr + base + offs).to(tl.float32)
    mean = tl.sum(x, 0) / N
    xc = x - mean
    var = tl.sum(xc * xc, 0) / N
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + offs).to(tl.float32)
    b = tl.load(bias_ptr + offs).to(tl.float32)
    y = xc * rstd * w + b  # normalized values (positive for default affine LN)

    # ---- per-row product over dim=1: sequential scalar left-fold in fp64 ----
    # torch.prod over dim=1 is a deterministic left-fold; a matching fp64
    # left-fold (each y[i] cast fp32->fp64 exactly) reproduces the reference
    # bit-exactly, including its fp32->0 / fp64->huge under/overflow.
    y64 = y.to(tl.float64)
    acc = tl.full((), 1.0, dtype=tl.float64)
    for i in tl.range(0, N):
        v = tl.load(y64 + i)
        acc = acc * v
    tl.store(out_ptr + row, acc)


def _layernorm_prod(x, weight, bias, eps):
    B, N = x.shape
    x32 = x.float()
    out = torch.empty((B, 1), device=x32.device, dtype=torch.float64)
    _layernorm_prod_kernel[(B,)](x32, weight, bias, out, eps, N)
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
