import torch
import triton
import triton.language as tl


@triton.jit
def _square_ge_0_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    x = tl.load(X + block_off, mask=block_mask)
    xsq = x * x
    ge = xsq >= tl.full_like(xsq, 0, dtype=xsq.dtype)
    tl.store(OUT + block_off, ge, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _square_ge_0_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
