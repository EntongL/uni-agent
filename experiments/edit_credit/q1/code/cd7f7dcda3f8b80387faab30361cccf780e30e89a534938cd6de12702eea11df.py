import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, width):
    # x is (batch, channel, height, width); reduce over dim=2 (width)
    # each program handles one (batch, channel, height) row
    row = tl.program_id(0)
    base = row * width
    offs = tl.arange(0, width)
    x = tl.load(x_ptr + base + offs)
    # mish: x * tanh(softplus(x)); tanh(y) = (e^y - e^-y)/(e^y + e^-y)
    softplus = tl.log(1.0 + tl.exp(x))
    e_pos = tl.exp(softplus)
    e_neg = tl.exp(-softplus)
    tanh_val = (e_pos - e_neg) / (e_pos + e_neg)
    mish = x * tanh_val
    result = tl.prod(mish, axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, channel, height, width = x.shape
        out = torch.empty((batch, channel, height), device=x.device, dtype=x.dtype)
        _mish_prod_kernel[(batch * channel * height,)](x, out, width)
        return out
