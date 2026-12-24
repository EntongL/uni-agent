import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_prod_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                    N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = x_ptr + row * N
    x = tl.load(base + offs, mask=mask, other=0.0)
    mean = tl.sum(x, 0) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, 0) / N
    rstd = tl.rsqrt(var + eps)
    w = tl.load(weight_ptr + offs, mask=mask, other=0.0)
    b = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    y = (diff * rstd) * w + b
    logsum = tl.sum(tl.log(tl.abs(y)), 0)
    negcnt = tl.sum(tl.where(y < 0, 1.0, 0.0), 0)
    prod = tl.exp(logsum) * tl.where((negcnt % 2.0) == 0.0, 1.0, -1.0)
    tl.store(out_ptr + row, prod)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape)
        self.eps = self.layer_norm.eps
        self.n = self.layer_norm.normalized_shape[-1]

    def forward(self, x):
        weight = self.layer_norm.weight
        bias = self.layer_norm.bias
        N = self.n
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _ln_prod_kernel[(x.shape[0],)](
            x, weight, bias, out, N, self.eps, BLOCK_SIZE=BLOCK_SIZE)
        return out.unsqueeze(-1)
