import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _affine_scalar_kernel(
    x_ptr,
    out_ptr,
    a,
    b,
    total,
    BLOCK_SIZE: tl.constexpr,
):
    # Affine elementwise op: out = (x - a) * b
    # a and b are scalar broadcast constants passed as scalar values.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = (x - a) * b
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        # a and b are scalar broadcast constants; store as python floats so they
        # can be passed to the Triton kernel as scalar values.
        self.a = float(a.item())
        self.b = float(b.item())

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        total = x.numel()
        if total == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _affine_scalar_kernel[grid](
            x, out, self.a, self.b, total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
