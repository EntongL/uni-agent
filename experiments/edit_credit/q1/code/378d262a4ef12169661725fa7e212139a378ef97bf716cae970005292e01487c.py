import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    tl.store(OUT + pid, tl.prod(x, axis=0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.reshape(-1)
        n = x.numel()
        BLOCK_SIZE = 1024
        num_blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
        partial = torch.empty((num_blocks,), dtype=x.dtype, device=x.device)
        _prod_kernel[(num_blocks,)](x, partial, n, BLOCK_SIZE=BLOCK_SIZE)
        prod_val = torch.prod(partial)
        result = torch.argmax(prod_val)
        return result
