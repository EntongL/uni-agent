import torch

import triton
import triton.language as tl


@triton.jit
def _neg_expm1_kernel(X, Y, total_elems, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offs = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offs < total_elems
    x = tl.load(X + block_offs, mask=mask)
    out = tl.exp(-x - 1.0) + 1.0
    tl.store(Y + block_offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        total_elems = x.numel()
        BLOCK_SIZE = 1024
        _neg_expm1_kernel[(triton.cdiv(total_elems, BLOCK_SIZE),)](
            x, y, total_elems, BLOCK_SIZE=BLOCK_SIZE
        )
        return y
