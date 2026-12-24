import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, N, scalar, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(X + offs, mask=mask, other=float('inf'))
    vals = vals + scalar
    # Sort vals ascending using an insertion/bubble approach over the block.
    # Simple O(BLOCK^2) selection sort via repeated argmin.
    result = tl.zeros([BLOCK], dtype=vals.dtype)
    remaining = vals
    for i in tl.range(0, BLOCK):
        idx = tl.argmin(remaining, axis=0)
        # gather value at idx
        val = tl.sum(tl.where(tl.arange(0, BLOCK) == idx, remaining, 0.0))
        result = tl.where(tl.arange(0, BLOCK) == i, val, result)
        remaining = tl.where(tl.arange(0, BLOCK) == idx, float('inf'), remaining)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        block = max(16, triton.next_power_of_2(n))
        _add_sort_kernel[(1,)](
            x, out, n, self.scalar, BLOCK=block,
        )
        return out
