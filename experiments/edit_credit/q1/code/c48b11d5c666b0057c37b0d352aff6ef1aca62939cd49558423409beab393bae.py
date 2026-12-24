import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_prod_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x_base = x_ptr + row * N
    mask = offs < N

    x = tl.load(x_base + offs, mask=mask, other=0.0)
    x = x.to(tl.float32)

    mean = tl.sum(x, 0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / N
    rstd = tl.math.rsqrt(var + eps)

    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    y = xc * rstd * w + b
    prod = tl.prod(y, 0)

    out_base = out_ptr + row
    tl.store(out_base + offs, tl.where(mask, prod, 0.0), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape)

    def forward(self, x):
        weight = self.layer_norm.weight
        bias = self.layer_norm.bias
        eps = self.layer_norm.eps
        x2d = x.reshape(-1, x.shape[-1])
        M = x2d.shape[0]
        N = x2d.shape[1]
        out = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _layernorm_prod_kernel[(M,)](
            x2d, weight, bias, out,
            M, N, eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(*x.shape[:-1], N)
