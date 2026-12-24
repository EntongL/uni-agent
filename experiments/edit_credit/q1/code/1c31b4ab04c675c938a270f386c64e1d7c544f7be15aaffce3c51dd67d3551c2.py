import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _addcmul_kernel(
    a_ptr, b_ptr, out_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    a = tl.load(a_ptr + offs)
    b = tl.load(b_ptr + offs)
    # addcmul(a, b, a) = a + b * a
    tl.store(out_ptr + offs, a + b * a)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.input_shape = input_shape
        self.weight_shape = weight_shape

    def forward(self, x):
        x = F.pad(x, (self.pad_width, self.pad_width, self.pad_height, self.pad_height),
                  value=self.value)
        a = x.contiguous()
        w = self.weight.contiguous()
        out = torch.empty_like(a)
        total = a.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _addcmul_kernel[grid](a, w, out, BLOCK_SIZE=BLOCK_SIZE)
        return out
