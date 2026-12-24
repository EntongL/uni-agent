import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_even_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)

    # torch.round == numpy round == IEEE half-to-even rounding.
    # Emulate without relying on the (device-dependent) C cast mode:
    #  floor(x + 0.5)  rounds +0.5 ties up;  floor(x - 0.5) rounds -0.5 ties down.
    #  When x is a half-integer the two differ by 1 -> pick the even one.
    xf = x.to(tl.float64)
    up = tl.floor(xf + 0.5)
    down = tl.floor(xf - 0.5)
    is_half = tl.abs((x - tl.floor(xf)) - 0.5) < 1e-9
    up_even = (up % 2.0) == 0.0
    out = tl.where(is_half, tl.where(up_even, up, down), up)

    # preserve the exact input dtype (torch.round keeps the dtype)
    y = out.to(X.dtype.element_ty)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)
        if n_elements == 0:
            return out

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _round_even_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
