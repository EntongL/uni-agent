import torch
import triton
import triton.language as tl


@triton.jit
def _clip_sqrt_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offs = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offs < n_elements
    x = tl.load(X + block_offs, mask=mask)
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)
    x = tl.sqrt(x)
    tl.store(Y + block_offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clip_sqrt_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
