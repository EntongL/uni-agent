import torch
import triton
import triton.language as tl


@triton.jit
def _kern_cumsum_grid_add(
    Xp, Op,
    C, H, W,
    HW, CH, NCHW,
    NELEM,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    i = offs
    mask = i < NELEM
    # output linear index i -> (n, c, h, w)
    w = i % W
    h = (i // W) % H
    c = (i // HW) % C
    n = i // NCHW
    j = h * W + w  # spatial index within (n,c) slice == i % HW

    # cumulative sum over channels c' in [0, C) at (n, h, w)
    base = n * NCHW + j
    acc = tl.zeros((BLOCK_SIZE,), dtype=Xp.dtype.element_ty)
    for cp in tl.range(0, C):
        v = tl.load(Xp + base + cp * CH, mask=mask, other=0.0)
        acc = acc + v
        sel = (cp == c) & mask
        res = acc + (2 * c + 1) * (h + w).to(Xp.dtype.element_ty)
        tl.store(Op + i, res, mask=sel)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        if self.dim != 1:
            xcs = torch.cumsum(x, self.dim)
            grid = torch.meshgrid(*[torch.arange(size) for size in xcs.shape[1:]], indexing="ij")
            grid = torch.stack(grid, dim=0)
            return xcs + grid.to(x.device)

        N, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        HW = H * W
        CH = C * HW
        NCHW = C * HW
        NELEM = N * C * H * W
        BLOCK_SIZE = triton.next_power_of_2(max(NELEM, 16))
        _kern_cumsum_grid_add[(1,)](
            x, out,
            C, H, W,
            HW, CH, NCHW,
            NELEM,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
