import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, width, height):
    # each program handles one (batch, channel) slice: prod over dim=2 (width)
    batch = tl.program_id(0)
    channel = tl.program_id(1)
    base = (batch * height + channel) * width
    offs = tl.arange(0, width)
    x = tl.load(x_ptr + base + offs)
    # mish: x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
    softplus = tl.log(1.0 + tl.exp(x))
    mish = x * tl.tanh(softplus)
    result = tl.prod(mish, axis=0)
    tl.store(out_ptr + batch * height + channel, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, channel, height, width = x.shape
        out = torch.empty((batch, channel, height), device=x.device, dtype=x.dtype)
        _mish_prod_kernel[(batch, channel)](x, out, width, height)
        return out
