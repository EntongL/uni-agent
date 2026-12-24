import torch
import triton
import triton.language as tl


# Reference operator:
#   x = torch.floor(x)
#   x = torch.max(x)
#   return x
# Input: a single float tensor (e.g. (64, 128)). Output: 0-dim scalar tensor
# holding the maximum of the elementwise-floored input, in the input dtype.


@triton.jit
def _floor_max_kernel(
    X,
    OUT,
    total,
    BLOCK_SIZE: tl.constexpr,
):
    # Single-program reduction over the flattened input.
    # Tracks max(floor(x)) across all `total` elements.
    base = tl.program_id(0)  # always 0 (grid of 1)
    acc = float("-inf")

    # Loop over contiguous tiles of the flattened tensor.
    block_start = 0
    for _ in tl.range(0, (total + BLOCK_SIZE - 1) // BLOCK_SIZE):
        offs = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        x = tl.load(X + offs, mask=mask)
        xf = tl.floor(x)
        # Treat masked lanes as -inf so they never win the max.
        xf = tl.where(mask, xf, float("-inf"))
        acc = tl.maximum(acc, tl.max(xf, 0))
        block_start += BLOCK_SIZE

    tl.store(OUT + base, acc)


def _next_pow2(n: int) -> int:
    n = max(1, int(n))
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)

        # Choose a tile large enough to cover typical shapes but bounded.
        BLOCK_SIZE = min(_next_pow2(total), 1024)
        if BLOCK_SIZE < 1:
            BLOCK_SIZE = 1

        _floor_max_kernel[(1,)](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
