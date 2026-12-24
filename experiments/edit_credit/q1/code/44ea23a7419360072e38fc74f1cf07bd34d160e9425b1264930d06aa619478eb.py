import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, width: tl.constexpr):
    # each program handles one (batch, height) row of length width
    row = tl.program_id(0)
    cols = tl.arange(0, width)
    vals = tl.load(x_ptr + row * width + cols)
    # mish: x * tanh(softplus(x)), tanh(ln(1 + e^x)) = (e^x - 1) / (e^x + 1)
    ex = tl.exp(vals)
    v = vals * (ex - 1.0) / (ex + 1.0)
    # pairwise product tree reduction using tl.split on trailing dim of 2
    v = tl.reshape(v, (width // 2, 2))
    a, b = tl.split(v)
    v = a * b
    v = tl.reshape(v, (width // 4, 2))
    a, b = tl.split(v)
    v = a * b
    v = tl.reshape(v, (width // 8, 2))
    a, b = tl.split(v)
    v = a * b
    v = tl.reshape(v, (width // 16, 2))
    a, b = tl.split(v)
    v = a * b
    v = tl.reshape(v, (width // 32, 2))
    a, b = tl.split(v)
    v = a * b
    result = tl.sum(v)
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
