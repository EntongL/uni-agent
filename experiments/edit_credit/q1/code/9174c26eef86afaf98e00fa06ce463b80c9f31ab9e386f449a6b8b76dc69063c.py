import torch
import triton
import triton.language as tl


@triton.jit
def _log2_rem2_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    l2 = tl.log2(x)
    # remainder(l2, 2): match torch.remainder sign semantics
    res = l2 - tl.floor(l2 / 2.0) * 2.0
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        n_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        if n_blocks == 0:
            return out
        grid = (n_blocks,)
        _log2_rem2_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
