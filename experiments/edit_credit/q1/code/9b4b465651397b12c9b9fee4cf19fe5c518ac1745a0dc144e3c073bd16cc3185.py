import torch
import triton
import triton.language as tl


@triton.jit
def _kern_cumsum_grid_add(
    Xp, Op,
    C, H, W,
    HW, X_CHAN, X_BATCH, OUT_M,
    NELEM,
    N_IS_ONE,
    BLOCK_SIZE: tl.constexpr,
):
    # x (N,C,H,W) contiguous: x[n,c,h,w] = n*X_BATCH + c*X_CHAN + h*W + w
    # out (OUT0,C,H,W) contiguous: e = m*OUT_M + c*HW + h*W + w
    offs = tl.arange(0, BLOCK_SIZE)
    e = offs
    mask = e < NELEM
    w = e % W
    h = (e // W) % H
    c = (e // HW) % C
    m = e // OUT_M
    n_src = tl.where(N_IS_ONE, 0, m)

    j = h * W + w  # spatial offset within a (n, c) plane
    base = n_src * X_BATCH + j
    acc = tl.zeros((BLOCK_SIZE,), dtype=Xp.dtype.element_ty)
    for cp in tl.range(0, C):
        v = tl.load(Xp + base + cp * X_CHAN, mask=mask, other=0.0)
        acc = acc + v
        sel = (cp == c) & mask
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
        if N == 1:
            OUT0 = C
        elif C == 1:
            OUT0 = N
        else:
            OUT0 = N
        out_shape = (OUT0, C, H, W)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        HW = H * W
        X_CHAN = H * W          # x channel stride
        X_BATCH = C * H * W     # x batch stride
        OUT_M = C * H * W       # out m-stride
        NELEM = OUT0 * C * H * W
        BLOCK_SIZE = triton.next_power_of_2(max(NELEM, 16))
        _kern_cumsum_grid_add[(1,)](
            x, out,
            C, H, W,
            HW, X_CHAN, X_BATCH, OUT_M,
            NELEM,
            N == 1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
