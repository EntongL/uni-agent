import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_triu_kernel(x_ptr, bias_ptr, out_ptr, height, width, total,
                      BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    idx = row * width + col
    x = tl.load(x_ptr + idx)
    mask = tl.where(col > row, 1.0, 0.0)
    loss = tl.maximum(x, 0.0) - x * mask + tl.log(1.0 + tl.exp(-tl.abs(x)))
    tl.atomic_add(out_ptr, loss)


@triton.jit
def _finalize_kernel(partial_ptr, bias_ptr, out_ptr, total):
    s = tl.load(partial_ptr)
    bias = tl.load(bias_ptr)
    tl.store(out_ptr, s / total + bias)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.height = int(input_size ** 0.5)
        self.width = self.height
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        partial = torch.zeros((), device=x.device, dtype=x.dtype)
        grid = (self.height, self.width)
        _bce_triu_kernel[grid](x, self.bias, partial, self.height, self.width,
                               self.input_size, BLOCK=1)
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _finalize_kernel[(1,)](partial, self.bias, out, self.input_size)
        return out
