import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_triu_kernel(x_ptr, out_ptr, height, width,
                      BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    row = tl.program_id(1)
    col = tl.program_id(2)
    idx = batch * (height * width) + row * width + col
    x = tl.load(x_ptr + idx)
    # target = triu(x, diagonal=1): x where col > row else 0
    target = tl.where(col > row, x, 0.0)
    # binary_cross_entropy_with_logits(x, target)
    # loss = max(x,0) - x*target + log(1 + exp(-|x|))
    loss = tl.maximum(x, 0.0) - x * target + tl.log(1.0 + tl.exp(-tl.abs(x)))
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
        batch = x.shape[0]
        total = batch * self.input_size
        partial = torch.zeros((), device=x.device, dtype=x.dtype)
        grid = (batch, self.height, self.width)
        _bce_triu_kernel[grid](x, partial, self.height, self.width, BLOCK=1)
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _finalize_kernel[(1,)](partial, self.bias, out, total)
        return out
