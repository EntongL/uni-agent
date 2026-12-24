import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_triu_full_kernel(X, Y, H, W, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    """
    X/Y shape: (..., C, H, W) contiguous, H==W square on the last two dims.
    Program (pid_r, plane): handles one plane and a row block [r0, r0+BLOCK_R).
    Computes relu6(x) then zeros out the non-strictly-upper part (row>=col)
    of the HxW plane (torch.triu(x, diagonal=1)).
    """
    pid_r = tl.program_id(0)
    plane = tl.program_id(1)
    base = plane * (H * W)

    r0 = pid_r * BLOCK_R
    rr = r0 + tl.arange(0, BLOCK_R)          # (BLOCK_R,) row indices
    rmask_row = rr < H

    for cc0 in tl.range(0, W, BLOCK_C):
        jj = cc0 + tl.arange(0, BLOCK_C)     # (BLOCK_C,) column indices
        cmask = jj < W
        rowm = rr[:, None]
        colm = jj[None, :]
        fullmask = rmask_row[:, None] & cmask[None, :]
        ptr = X + base + rowm * W + colm
        xv = tl.load(ptr, mask=fullmask, other=0.0)
        v = tl.minimum(tl.maximum(xv, 0.0), 6.0)
        keep = colm > rowm                    # strictly upper triangle (diag=1)
        out = tl.where(fullmask & keep, v, 0.0)
        tl.store(Y + base + rowm * W + colm, out, mask=fullmask)


def _npow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        H, W = int(shape[-2]), int(shape[-1])
        outer = 1
        for d in shape[:-2]:
            outer *= int(d)
        plane_count = outer
        y = torch.empty_like(x)

        if plane_count > 0 and H > 0 and W > 0:
            BLOCK_C = 32
            BLOCK_R = 32
            gr = triton.cdiv(W, BLOCK_R)
            _relu6_triu_full_kernel[(gr, plane_count)](x, y, H, W,
                                                       BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return y
