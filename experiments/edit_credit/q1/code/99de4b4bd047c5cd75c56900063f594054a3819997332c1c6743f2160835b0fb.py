import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_tril_kernel(x_ptr, out_ptr, N, power_exponent, tril_dimension,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.math.pow(x, power_exponent)
    # Map flat index back to (h, w) within the last two dims (16x16)
    h = offs // 16
    w = offs % 16
    keep = (w - h) <= tril_dimension
    y = tl.where(keep & mask, y, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_exponent, tril_dimension):
        super().__init__()
        self.power_exponent = power_exponent
        self.tril_dimension = tril_dimension

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(N, BLOCK),)
        _pow_tril_kernel[grid](
            x, out, N, self.power_exponent, self.tril_dimension,
            BLOCK=BLOCK,
        )
        return out
