import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, height, width, BLOCK_HW: tl.constexpr):
    batch = tl.program_id(0)
    # x shape: (batch, 1, height, width); dim=2 is height
    # product over height for each (batch, width)
    w = tl.program_id(1)
    # load column of height values for this width index
    h_offsets = tl.arange(0, BLOCK_HW)
    mask = h_offsets < height
    vals = tl.load(x_ptr + batch * height * width + h_offsets * width + w, mask=mask, other=1.0)
    # mish: x * tanh(softplus(x)) = x * tanh(ln(1+exp(x)))
    softplus = tl.log(1.0 + tl.exp(vals))
    mish = vals * tl.tanh(softplus)
    result = tl.prod(mish, axis=0)
    tl.store(out_ptr + batch * width + w, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, _, height, width = x.shape
        out = torch.empty((batch, width), device=x.device, dtype=torch.float32)
        BLOCK_HW = 32
        grid = (batch, width)
        _mish_prod_kernel[grid](x, out, height, width, BLOCK_HW=BLOCK_HW)
        return out
