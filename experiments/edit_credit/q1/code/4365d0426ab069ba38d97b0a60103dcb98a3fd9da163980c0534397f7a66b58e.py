import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, height, width, block_size: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one (batch, channel) slice: height x width
    base = pid * height * width
    # load the full height x width tile
    offs = tl.arange(0, block_size)
    mask = offs < (height * width)
    x = tl.load(x_ptr + base + offs, mask=mask, other=1.0)
    # mish: x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
    softplus = tl.log(1.0 + tl.exp(x))
    mish = x * tl.math.tanh(softplus)
    # product over the dim (height*width elements)
    result = tl.prod(mish, axis=0)
    tl.store(out_ptr + pid, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, channel, height, width = x.shape
        out = torch.empty((batch, channel), device=x.device, dtype=x.dtype)
        block_size = 4096
        grid = (batch * channel,)
        _mish_prod_kernel[grid](x, out, height, width, block_size=block_size)
        return out
