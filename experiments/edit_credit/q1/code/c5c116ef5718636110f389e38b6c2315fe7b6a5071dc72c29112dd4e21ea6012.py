import torch
import triton
import triton.language as tl


@triton.jit
def _kern_cumsum_grid_add(
    Xp, Op,
    C, H, W,
    HW, CH, NCHW,
    OUT0, NELEM,
    N_IS_ONE,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    e = offs
    mask = e < NELEM
    # output linear index e -> (m, c, h, w) over shape (OUT0, C, H, W)
    w = e % W
    h = (e // W) % H
    c = (e // HW) % C
    m = e // CH
    # cumsum source batch index: x has N==1 so always 0, else m
    n_src = tl.where(N_IS_ONE, 0, m)

    j = h * W + w  # spatial index within (n, c) slice
    base = n_src * NCHW + j
    acc = tl.zeros((BLOCK_SIZE,), dtype=Xp.dtype.element_ty)
    for cp in tl.range(0, C):
        v = tl.load(Xp + base + cp * CH, mask=mask, other=0.0)
        acc = acc + v
        sel = (cp == c) & mask
        # grid term: (m==0)*c + (m==1)*h + (m==2)*w
        gterm = (tl.where(m == 0, c, 0) + tl.where(m == 1, h, 0)
                 + tl.where(m == 2, w, 0)).to(Xp.dtype.element_ty)
        res = acc + gterm
        tl.store(Op + e, res, mask=sel)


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
        # output shape: broadcast of (N,C,H,W) and (C,C,H,W) on dim0
        if N == 1:
            OUT0 = C
        elif C == 1:
            OUT0 = N
        else:
            OUT0 = N  # assume N == C
        out_shape = (OUT0, C, H, W)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        HW = H * W
        CH = C * HW
        NCHW = C * HW
        NELEM = OUT0 * C * H * W
        BLOCK_SIZE = triton.next_power_of_2(max(NELEM, 16))
        _kern_cumsum_grid_add[(1,)](
            x, out,
            C, H, W,
            HW, CH, NCHW,
            OUT0, NELEM,
            N == 1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
