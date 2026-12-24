import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, width):
    # each program handles one (batch, height) row of length width
    row = tl.program_id(0)
    cols = tl.arange(0, width)
    vals = tl.load(x_ptr + row * width + cols)
    # mish: x * tanh(softplus(x)), softplus(x) = ln(1 + exp(x))
    # tanh(ln(1 + e^x)) = (e^x - 1) / (e^x + 1)
    ex = tl.exp(vals)
    mish = vals * (ex - 1.0) / (ex + 1.0)
    result = tl.prod(mish, axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        out = torch.empty((batch, channels, height), dtype=x.dtype, device=x.device)
        grid = (batch * height,)
        _mish_prod_kernel[grid](x, out, width)
        return out
