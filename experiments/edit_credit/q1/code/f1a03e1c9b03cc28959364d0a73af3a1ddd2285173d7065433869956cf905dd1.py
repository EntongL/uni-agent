import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, height, width):
    b = tl.program_id(0)
    # load the (height, width) slice for this batch element
    h = tl.arange(0, height)
    w = tl.arange(0, width)
    idx = h[:, None] * width + w[None, :]
    vals = tl.load(x_ptr + b * height * width + idx)
    # mish: x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
    softplus = tl.log(1.0 + tl.exp(vals))
    mish = vals * tl.tanh(softplus)
    result = tl.prod(mish, axis=1)  # product over width -> (height,)
    tl.store(out_ptr + b * height + h, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((batch_size, 1, height), dtype=x.dtype, device=x.device)
        _mish_prod_kernel[(batch_size,)](x, out, height, width)
        return out
