import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_diag_kernel(
    Xp,            # pointer to input x row 0, contiguous feature axis width FULL_W
    Op,            # pointer to output, shape (H, H)
    H,             # half feature size (diag length)
    FULL_W,        # full input feature width (2*H)
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Single program covers the whole (H, H) output tile (H small).
    r = tl.arange(0, BLOCK_H)
    c = tl.arange(0, BLOCK_W)
    rmask = r < H
    cmask = c < H

    # GLU(dim=1) on (1, FULL_W): g[i] = x[0, i] * sigmoid(x[0, i + H])
    xi_lo = tl.load(Xp + r, mask=rmask, other=0.0)
    xi_hi = tl.load(Xp + (r + H), mask=rmask, other=0.0)
    g = xi_lo * tl.sigmoid(xi_hi)                       # shape (BLOCK_H,)

    # out[i, j] = g[i] if i == j else 0  (torch.diag of 1-D vector)
    diag_mask = (r[:, None] == c[None, :])
    store_mask = rmask[:, None] & cmask[None, :]
    vals = tl.where(diag_mask, g[:, None], 0.0)
    optr = Op + r[:, None] * H + c[None, :]
    tl.store(optr, vals, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        # GLU over the feature dim splits it in half; diag length = input_size // 2.
        self.H = input_size // 2

    def forward(self, x):
        H = self.H
        FULL_W = x.shape[-1]
        out = torch.empty((H, H), device=x.device, dtype=x.dtype)

        # next_power_of_2 rounds up to a valid power-of-2 block covering H (H>=1).
        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_W = triton.next_power_of_2(H)
        _glu_diag_kernel[(1,)](x, out, H, FULL_W, BLOCK_H, BLOCK_W)
        return out
