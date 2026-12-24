import torch
import triton
import triton.language as tl


@triton.jit
def _isinf_masked_fill_kernel(X, OUT, n_elem, INF_VAL, BLOCK_SIZE: tl.constexpr):
    # Single program loops over the whole flattened tensor in tiles.
    base = tl.program_id(0) * BLOCK_SIZE
    for start in tl.range(base, n_elem, BLOCK_SIZE * tl.num_programs(0)):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elem
        x = tl.load(X + offsets, mask=mask, other=0.0)
        # match torch.isinf: true for +/-inf, false for NaN and finite
        xinf = (tl.abs(x) == INF_VAL)
        xout = tl.where(xinf, 0.0, x)
        tl.store(OUT + offsets, xout, mask=mask)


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
        _isinf_masked_fill_kernel[(1,)](x, out, n_elem, INF_VAL, BLOCK_SIZE=BLOCK_SIZE)
        return out
