import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_triu_kernel(x_ptr, bias_ptr, out_ptr, height, width,
                      BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    # element index in the flattened (height*width) vector
    idx = row * width + col
    x = tl.load(x_ptr + idx)
    # mask = triu(x, diagonal=1): 1 where col > row else 0
    mask = tl.where(col > row, 1.0, 0.0)
    # binary_cross_entropy_with_logits(x, mask)
    # loss = max(x,0) - x*mask + log(1 + exp(-|x|))
    loss = tl.maximum(x, 0.0) - x * mask + tl.log(1.0 + tl.exp(-tl.abs(x)))
    bias = tl.load(bias_ptr)
    tl.store(out_ptr + idx, loss + bias)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.height = int(input_size ** 0.5)
        self.width = self.height
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        grid = (self.height, self.width)
        _bce_triu_kernel[grid](x, self.bias, out, self.height, self.width,
                               BLOCK=1)
        return out
