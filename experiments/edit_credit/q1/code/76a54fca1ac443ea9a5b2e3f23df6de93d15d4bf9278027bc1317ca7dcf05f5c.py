import torch
import triton
import triton.language as tl


@triton.jit
def _square_ge_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    xsq = tl.square(x)
    result = tl.ge(xsq, 0.0)
    tl.store(Y + block_offset, result, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _square_ge_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
