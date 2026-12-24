import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    xr = tl.maximum(x, 0.0)
    diff = xr - y
    tl.store(out_ptr + pid, tl.sum(diff * diff, axis=0))


@triton.jit
def _reduce_kernel(partial_ptr, out_ptr, num_blocks, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < num_blocks
    vals = tl.load(partial_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(vals, axis=0)
    tl.store(out_ptr, total / num_blocks)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        numel = x.numel()
        BLOCK = 1024
        num_blocks = (numel + BLOCK - 1) // BLOCK
        partial = torch.empty(num_blocks, dtype=torch.float32, device=x.device)
        out = torch.empty((), dtype=torch.float32, device=x.device)
        _relu_mse_kernel[(num_blocks,)](x, y, partial, numel, BLOCK=BLOCK)
        red_block = 256
        _reduce_kernel[(1,)](partial, out, num_blocks, BLOCK=red_block)
        return out
