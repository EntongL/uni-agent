import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_meshgrid_kernel(
    X, O,
    B, C, H, W,
    dim,
    BM: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BM
    offs = base + tl.arange(0, BM)
    m = B * C * H * W
    valid = offs < m

    # Decompose flat index into (b, c, h, w).
    hw = offs % W
    hh = (offs // W) % H
    cc = (offs // (H * W)) % C
    bb = offs // (C * H * W)

    # Cumsum axis length and flat stride (generic over dim).
    len_b = B * tl.where(dim == 0, 1, 0) + C * tl.where(dim == 1, 1, 0) \
        + H * tl.where(dim == 2, 1, 0) + W * tl.where(dim == 3, 1, 0)

    # Meshgrid offset = index of the cumsum-axis coordinate (0 for dim>=3).
    off_grid = bb * tl.where(dim == 0, 1, 0) \
        + cc * tl.where(dim == 1, 1, 0) \
        + hh * tl.where(dim == 2, 1, 0) \
        + hw * tl.where(dim == 3, 1, 0)

    # Base flat index with the cumsum-axis coordinate forced to 0.
    base_i = tl.where(dim == 0,
                      cc * H * W + hh * W + hw,
                      tl.where(dim == 1,
                               bb * C * H * W + hh * W + hw,
                               tl.where(dim == 2,
                                        bb * C * H * W + cc * H * W + hw,
                                        bb * C * H * W + cc * H * W + hh * W)))

    # Per-position flat offsets along the cumsum axis.
    pos = tl.arange(0, 64)
    ps = pos < len_b
    if dim == 0:
        off_p = pos * C * H * W
    elif dim == 1:
        off_p = pos * H * W
    elif dim == 2:
        off_p = pos * W
    else:
        off_p = pos
    off_p = tl.where(ps, off_p, 0)

    ptrs = X + base_i[:, None] + off_p[None, :]
    vals = tl.load(ptrs, mask=ps[None, :], other=0.0)

    acc = tl.cumsum(vals, axis=1)
    sel = (pos[None, :] == off_grid[:, None]) & ps[None, :]
    cs = tl.sum(tl.where(sel, acc, 0.0), axis=1)

    out = cs + off_grid.to(cs.dtype)
    tl.store(O + offs, out, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x):
        dim = self.dim
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BM = 64
        total = B * C * H * W
        grid = (triton.cdiv(total, BM),)
        _cumsum_meshgrid_kernel[grid](
            x, out, B, C, H, W, dim, BM=BM
        )
        return out
