import torch
import triton
import triton.language as tl


@triton.jit
def _floor_max_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # single program reduces the whole flattened tensor by looping tiles.
    # accumulator kept as a 1-element block so store pointer is a block too.
    m = tl.full((1,), float("-inf"), dtype=X.dtype.element_ty)
    offs = tl.arange(0, BLOCK_SIZE)
    one = tl.full((1,), 1, dtype=tl.int32)
    for start in tl.range(0, N, BLOCK_SIZE):
        idx = start * one + offs
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=float("-inf"))
        xf = tl.floor(x)
        xf = tl.where(mask, xf, float("-inf"))
        tb = tl.max(xf, 0)  # scalar
        m = tl.maximum(m, tl.full((1,), tb, dtype=X.dtype.element_ty))
    tl.store(OUT + tl.arange(0, 1), m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.reshape(-1)
        N = x.numel()
        out = torch.empty(1, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        _floor_max_kernel[(1,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(())
