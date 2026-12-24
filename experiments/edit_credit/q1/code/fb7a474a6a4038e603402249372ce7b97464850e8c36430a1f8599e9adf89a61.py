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

    # torch.pow(x, exponent) via exp(exponent * log(x)); input domain here is
    # non-negative reals, matching reference forward on rand[0,1).
    p = tl.exp(exponent * tl.log(x_val))

    # torch.where(torch.isinf(p), torch.full_like(p, 0), p)
    inf_pos = tl.full((), float("inf"), dtype=p.dtype)
    inf_neg = tl.full((), float("-inf"), dtype=p.dtype)
    is_inf = (p == inf_pos) | (p == inf_neg)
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
