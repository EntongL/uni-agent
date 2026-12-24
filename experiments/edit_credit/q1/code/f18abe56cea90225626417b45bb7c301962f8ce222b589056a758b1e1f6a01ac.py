import torch
import triton
import triton.language as tl


@triton.jit
def _floor_sinc_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    xf = tl.floor(x)
    t = xf * 3.14159265358979323846
    num = tl.sin(t)
    val = tl.where(t == 0, 1.0, num / t)
    tl.store(Y + block_offset, val, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _floor_sinc_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
