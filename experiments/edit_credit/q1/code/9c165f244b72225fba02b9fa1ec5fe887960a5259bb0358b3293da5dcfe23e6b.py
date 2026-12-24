import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_prod_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N,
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
    y = tl.where(mask, y, 1.0)

    # Product reduction via sign * exp(sum(log|y|)), with exact zero handling.
    zero_mask = (y == 0.0)
    has_zero = tl.sum(zero_mask.to(tl.int32), 0)
    n_neg = tl.sum(tl.where(y < 0.0, 1, 0).to(tl.int32), 0)
    sign_prod = tl.where((n_neg % 2) == 0, 1.0, -1.0)
    log_abs = tl.log(tl.where(y == 0.0, 1.0, tl.abs(y)))
    log_sum = tl.sum(log_abs, 0)

    prod = sign_prod * tl.exp(log_sum)
    prod = tl.where(has_zero > 0, 0.0, prod)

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
            N, eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(*x.shape[:-1], N)
