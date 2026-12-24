import torch
import triton
import triton.language as tl


@triton.jit
def _neg_expm1_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offs = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offs < n_elements
    x = tl.load(X + block_offs, mask=block_mask)
    # reference: expm1(neg(x)) = exp(-x) - 1
    y = tl.exp(-x) - 1.0
    tl.store(OUT + block_offs, y, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_expm1_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
