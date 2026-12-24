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
    # mish: x * tanh(softplus(x)); tanh(y) = (e^y - e^-y)/(e^y + e^-y)
    # softplus(y) = ln(1 + e^x); e^softplus = 1 + e^x
    ex = tl.exp(vals)
    esp = 1.0 + ex            # e^softplus(x)
    esp_inv = 1.0 / esp       # e^-softplus(x)
    tanh_sp = (esp - esp_inv) / (esp + esp_inv)
    mish = vals * tanh_sp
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
