import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_loop_kernel(X, OUT, N, TILE: tl.constexpr):
    """
    Compute torch.cat(torch.split(ceil(x), SPLIT_SIZE, dim=SPLIT_DIM), dim=CAT_DIM).

    With the reference configuration (split along dim=1 and cat along the same
    dim, split size dividing the dim evenly), split followed by cat reconstructs
    the original logical layout, so the result equals ceil(x) with the same
    shape and contiguous layout as x. This kernel applies elementwise ceil over
    the flattened tensor using a fixed grid of programs that loop tiles via
    tl.num_programs(0).
    """
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * TILE
    base = pid * TILE
    for start in tl.range(base, N, stride):
        offs = start + tl.arange(0, TILE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        yc = tl.math.ceil(x)
        tl.store(OUT + offs, yc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super().__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        if N == 0:
            return out

        TILE = 1024
        NUM_PROGS = 256
        _ceil_split_cat_loop_kernel[(NUM_PROGS,)](x, out, N, TILE=TILE)
        return out
