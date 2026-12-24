import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    # tl.prod is unavailable; reduce the product with an elementwise loop.
    acc = 1.0
    for i in range(0, BLOCK_SIZE):
        off = base + i
        m = off < n
        v = tl.load(x_ptr + off, mask=m, other=1.0)
        acc = acc * v
    p = acc
    # Reference: torch.prod(x) -> scalar 0-d tensor, then torch.argmax(scalar).
    # argmax over a 0-d tensor returns index 0.
    arg = tl.where(p == p, 0, 0)
    tl.store(out_ptr, arg)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.reshape(-1)
        n = x.numel()
        out = torch.empty((), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _prod_argmax_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
