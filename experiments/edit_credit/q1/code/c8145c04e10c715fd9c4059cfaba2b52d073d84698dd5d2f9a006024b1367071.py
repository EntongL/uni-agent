import torch
import triton
import triton.language as tl


@triton.jit
def _floor_max_kernel(X, OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    # Single program loops over the whole (flattened) tensor computing max(floor(x)).
    m = float("-inf")
    base = tl.arange(0, BLOCK_SIZE)
    for start in range(0, total_elements, BLOCK_SIZE):
        offs = start + base
        mask = offs < total_elements
        x = tl.load(X + offs, mask=mask)
        x = tl.floor(x)
        x = tl.where(mask, x, float("-inf"))
        bm = tl.max(x, 0)
        m = tl.maximum(m, bm)
    tl.store(OUT, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        total_elements = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        _floor_max_kernel[(1,)](x, out, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
