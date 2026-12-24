import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_tan_kernel(
    out_ptr,
    n,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    if n > 1:
        v = offs.to(tl.float32) / (n - 1)
    else:
        v = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    res = tl.sin(v) / tl.cos(v)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.size(1)
        out = torch.empty((n,), dtype=torch.float32, device=x.device)
        if n > 0:
            BLOCK_SIZE = 128
            grid = (triton.cdiv(n, BLOCK_SIZE),)
            _linspace_tan_kernel[grid](out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
