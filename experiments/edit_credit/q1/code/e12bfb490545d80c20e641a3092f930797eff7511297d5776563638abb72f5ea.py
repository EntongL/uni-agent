import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_prod_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    eps,
    N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, N)
    row_base = x_ptr + pid * N

    x = tl.load(row_base + offs)

    mean = tl.sum(x, axis=0) / N
    xc = x - mean
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(weight_ptr + offs)
    b = tl.load(bias_ptr + offs)

    y = xc * rstd * w + b

    # product = sign * exp(sum(log(|y|))); sign = (-1)^{#negatives}
    neg = tl.where(y < 0, 1.0, 0.0)
    neg_cnt = tl.sum(neg, axis=0)
    sign = tl.where(neg_cnt % 2 == 0, 1.0, -1.0)
    log_prod = tl.sum(tl.math.log(tl.abs(y) + 1e-30), axis=0)
    prod = sign * tl.math.exp(log_prod)

    tl.store(out_ptr + pid, prod)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.normalized_shape = tuple(normalized_shape) if isinstance(
            normalized_shape, (list, tuple)) else (normalized_shape,)
        self.layer_norm = nn.LayerNorm(self.normalized_shape)

    def forward(self, x):
        N = self.normalized_shape[-1]
        eps = self.layer_norm.eps
        weight = self.layer_norm.weight
        bias = self.layer_norm.bias
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=x.dtype)
        grid = (x.shape[0],)
        _layer_norm_prod_kernel[grid](x, weight, bias, out, eps, N)
        return out
