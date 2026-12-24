import torch
import triton
import triton.language as tl


@triton.jit
def _isinf_masked_fill_kernel(X, OUT, n_elem, INF_VAL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem
    x = tl.load(X + offsets, mask=mask, other=0.0)
    # match torch.isinf: true for +/-inf, false for NaN and finite
    xinf = (tl.abs(x) == INF_VAL)
    xout = tl.where(xinf, 0.0, x)
    tl.store(OUT + offsets, xout, mask=mask)


def _next_pow2(n):
    n = max(int(n), 1)
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elem = x.numel()
        if n_elem == 0:
            return out
        INF_VAL = float("inf")
        BLOCK_SIZE = 128
        grid_blocks = _next_pow2(n_elem) // BLOCK_SIZE
        if grid_blocks > 65535:
            grid_blocks = 65535
        grid_blocks = max(grid_blocks, 1)
        _isinf_masked_fill_kernel[(grid_blocks,)](x, out, n_elem, INF_VAL, BLOCK_SIZE=BLOCK_SIZE)
        return out
