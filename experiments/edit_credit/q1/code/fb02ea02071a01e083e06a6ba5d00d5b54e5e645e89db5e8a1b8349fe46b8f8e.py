import torch
import triton
import triton.language as tl


@triton.jit
def _floor_max_kernel(X, OUT, N, H0, BLOCK_SIZE: tl.constexpr):
    # single program reduces the whole flattened tensor by looping tiles
    base = tl.program_id(0) * H0  # H0==0 for the only program
    m = tl.full((1,), float("-inf"), dtype=X.dtype.element_ty)
    offs = tl.arange(0, BLOCK_SIZE)
    for start in tl.range(0, N, BLOCK_SIZE):
        idx = start + offs
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=float("-inf"))
        xf = tl.floor(x)
        xf = tl.where(mask, xf, float("-inf"))
        tb = tl.max(xf, 0)
        m = tl.maximum(m, tb)
    tl.store(OUT + base, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.reshape(-1)
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        _floor_max_kernel[(1,)](x, out, N, 0, BLOCK_SIZE=BLOCK_SIZE)
        return out
