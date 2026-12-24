import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _acos_add_kernel(X, VALUE0, OUT, add_value, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    val0 = tl.load(VALUE0)  # scalar element of self.value (shape (1,))
    x = libdevice.acos(x)
    x = x + val0 + add_value
    tl.store(OUT + block_offset, x, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape, add_value):
        super().__init__()
        self.value = torch.nn.Parameter(torch.ones(*shape))
        self.add_value = add_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_add_kernel[grid](x, self.value, out, self.add_value, n_elements,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out
