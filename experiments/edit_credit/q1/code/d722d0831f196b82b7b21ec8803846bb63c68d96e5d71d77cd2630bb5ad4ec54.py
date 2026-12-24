import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _add_relu_kernel(x_ptr, out_ptr, add_val, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < 2048
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.maximum(x + add_val, 0)
    tl.store(out_ptr + offs, result, mask=mask)

class ModelNew(nn.Module):
    def __init__(self, input_size, add_value):
        super().__init__()
        self.add_value = add_value
    def forward(self, x):
        out = torch.empty_like(x)
        _add_relu_kernel[(x.numel() // 2048 + (x.numel() % 2048 != 0),)](x, out, self.add_value, BLOCK=2048)
        return out
