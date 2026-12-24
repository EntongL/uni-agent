import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_addcmul_kernel(x, weight, value, out,
                        batch_size, input_size,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    block_start = tl.program_id(1) * BLOCK_SIZE
    col_start = block_start
    cols = col_start + tl.arange(0, BLOCK_SIZE)
    mask = cols < input_size
    x_ptr = x + row * (2 * input_size)
    a = tl.load(x_ptr + cols, mask=mask)
    b = tl.load(x_ptr + input_size + cols, mask=mask)
    glu = a * tl.sigmoid(b)
    w = tl.load(weight + cols, mask=mask)
    v = tl.load(value + cols, mask=mask)
    result = glu + w * v
    tl.store(out + row * input_size + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.weight = nn.Parameter(torch.randn(input_size))
        self.value = nn.Parameter(torch.randn(input_size))
        self.input_size = input_size

    def forward(self, x):
        batch_size = x.shape[0]
        input_size = self.input_size
        out = torch.empty((batch_size, input_size), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (batch_size, triton.cdiv(input_size, BLOCK_SIZE))
        _glu_addcmul_kernel[grid](x, self.weight, self.value, out,
                                  batch_size, input_size,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return out
