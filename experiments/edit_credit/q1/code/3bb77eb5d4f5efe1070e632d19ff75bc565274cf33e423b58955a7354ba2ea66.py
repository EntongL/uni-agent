import torch
import triton
import triton.language as tl


@triton.jit
def _acos_add_kernel(X, VALUE, OUT, n_elements, add_value,
                     BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    v = tl.load(VALUE, mask=block_mask)  # VALUE has shape (1,), broadcast scalar
    y = tl.acos(x) + v + add_value
    tl.store(OUT + block_offset, y, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape, add_value):
        super(ModelNew, self).__init__()
        self.value = torch.nn.Parameter(torch.ones(*shape))
        self.add_value = add_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_add_kernel[grid](x, self.value, out, n_elements, self.add_value,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out
