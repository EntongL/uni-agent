import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_where_isinf_kernel(
    x_ptr, out_ptr,
    total,
    exponent,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    x_val = tl.load(x_ptr + offs, mask=mask, other=0.0)

    # torch.pow(x, exponent)
    p = tl.math.pow(x_val, exponent)

    # torch.where(torch.isinf(p), torch.full_like(p, 0), p)
    is_inf = tl.math.isinf(p)
    res = tl.where(is_inf, 0.0, p)

    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, exponent):
        super().__init__()
        self.exponent = exponent

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE: tl.constexpr = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pow_where_isinf_kernel[grid](
            x, out,
            total,
            self.exponent,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
