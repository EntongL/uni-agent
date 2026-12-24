import torch
import triton
import triton.language as tl


# Reference operator:
#   x = torch.floor(x)
#   x = torch.max(x)
#   return x
# Input: a single float tensor (e.g. (64, 128)). Output: 0-dim scalar tensor
# holding the maximum of the elementwise-floored input, in the input dtype.
#
# Single fused reduction kernel: one resident program sweeps the flattened
# input in fixed 1D tiles using tl.load / tl.floor / tl.max and stores the
# running scalar maximum. Host path uses no min() and no Python loops; the tile
# count is derived arithmetically and only the GPU tl.range loop remains.


@triton.jit
def _floor_max_scalar_kernel(
    X,        # *fp, flattened contiguous input, length total
    OUT,      # *fp, length 1
    total,    # i32 scalar element count
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0)  # grid is (1,)

    acc = float("-inf")
    n_tiles = (total + BLOCK_SIZE - 1) // BLOCK_SIZE

    for t in tl.range(0, n_tiles):
        offs = t * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        m = offs < total
        xv = tl.load(X + offs, mask=m)
        fl = tl.floor(xv)
        fl = tl.where(m, fl, float("-inf"))
        acc = tl.maximum(acc, tl.max(fl, 0))

    tl.store(OUT + base, acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xf = x.contiguous().reshape(-1)
        total = int(x.numel())
        out = torch.empty((), device=x.device, dtype=x.dtype)

        # Fixed tile geometry; masking covers any total. Single program sweep.
        BLOCK_SIZE = 1024
        _floor_max_scalar_kernel[(1,)](xf, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
