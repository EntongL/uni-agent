import torch
import triton
import triton.language as tl


@triton.jit
def _floor_max_kernel(X, Out, total_elems, BLOCK_SIZE: tl.constexpr):
    """One program reduces the whole (flattened) tensor: max(floor(x))."""
    acc = float("-inf")
    for start in tl.range(0, total_elems, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < total_elems
        x = tl.load(X + offs, mask=mask)
        xf = tl.floor(x)
        xf = tl.where(mask, xf, float("-inf"))
        bmax = tl.max(xf, 0)
        acc = tl.maximum(acc, bmax)
    tl.store(Out, acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xf = x.contiguous().reshape(-1)
        total_elems = xf.numel()
        out = torch.empty((), device=xf.device, dtype=xf.dtype)
        BLOCK_SIZE = 1024
        _floor_max_kernel[(1,)](xf, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out
