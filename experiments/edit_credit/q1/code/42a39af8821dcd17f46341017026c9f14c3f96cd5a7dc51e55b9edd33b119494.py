import torch
import torch.nn as nn
import triton
import triton.language as tl

# ----------------------------------------------------------------------------
# Operator (reference):
#   P = F.pad(x, (2, 2, 2, 2), value=pv)   # 2D constant pad: N, C, H+4, W+4
#   out = torch.flip(P, [0, 1])            # reverse batch dim N and channel dim C
#
# out[on, oc, oh, ow] = P[N-1-on, C-1-oc, oh, ow]
# P[n, c, h, w] = x[n, c, h-2, w-2]  if 2 <= h <= H+1 and 2 <= w <= W+1 else pv
# Only N and C are reversed; spatial dims are NOT reversed.
# ----------------------------------------------------------------------------


@triton.jit
def _padflip_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    pv,
    BLK: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_w = tl.program_id(1)

    ncb = N * C
    nb = ncb * H
    r = pid_r
    n = r // nb
    rem = r - n * nb
    c = rem // H
    h = rem - c * H

    w = pid_w * BLK + tl.arange(0, BLK)
    w2 = w + 2
    oh = h + 2
    ow = w2[None, :]

    # source spatial coords (h-2, w-2) valid iff 0<=h<H and 0<=w<W
    inx = (h >= 0) & (h < H)
    iny = (w >= 0) & (w < W)
    mx = iny[None, :]
    m2d = mx & inx

    nsrc = N - 1 - n
    csrc = C - 1 - c
    base = (nsrc * C + csrc) * H * W + h * W + w[None, :]

    xvals = tl.load(x_ptr + base, mask=m2d, other=0.0)
    pvfull = tl.full((1, BLK), pv, x_ptr.dtype.element_ty)
    vals = tl.where(m2d, xvals, pvfull)

    obase = (n * C + c) * ((H + 4) * (W + 4)) + oh * (W + 4) + ow
    omask = mx & ((w < W)[None, :])
    tl.store(out_ptr + obase, vals, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.pv = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pv = self.pv
        N, C, H, W = x.shape
        out = torch.empty((N, C, H + 4, W + 4), device=x.device, dtype=x.dtype)
        BLK = 32
        grid = (N * C * H, triton.cdiv(W, BLK))
        _padflip_kernel[grid](x, out, N, C, H, W, pv, BLK=BLK)
        return out
