import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    # Compute the product of all elements in x (scalar reduction), then take
    # argmax of that scalar (always 0, matching torch.argmax on a 0-dim tensor).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    vals = tl.load(x_ptr + offs, mask=mask, other=1.0)
    prod = tl.prod(vals, axis=0)
    # prod is a 0-dim scalar; argmax of a single element is index 0.
    tl.store(out_ptr, tl.full((), 0, dtype=tl.int64))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _prod_argmax_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
