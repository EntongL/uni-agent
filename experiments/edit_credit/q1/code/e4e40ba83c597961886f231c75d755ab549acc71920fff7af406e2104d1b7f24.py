import torch
import torch.nn as nn
import torch.nn.functional as F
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
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    hh = pid_h * BH + tl.arange(0, BH)
    ww = pid_w * BW + tl.arange(0, BW)
    # pad spatial dims -> output coords
    oh = hh + 2
    ow = ww + 2
    ohb = oh[None, :]
    owb = ow[:, None]

    inx = (hh >= 0) & (hh < H)
    iny = (ww >= 0) & (ww < W)
    m2d = iny[:, None] & inx[None, :]

    nsrc = N - 1 - pid_n
    csrc = C - 1 - pid_c
    base = (nsrc * C + csrc) * H * W + hh[None, :] * W + ww[:, None]

    xvals = tl.load(x_ptr + base, mask=m2d, other=0.0)
    pvfull = tl.full((BW, BH), pv, x_ptr.dtype.element_ty)
    vals = tl.where(m2d, xvals, pvfull)

    obase = (pid_n * C + pid_c) * ((H + 4) * (W + 4)) + ohb * (W + 4) + owb
    outmask = (oh < H + 4)[None, :] & (ow < W + 4)[:, None]
    tl.store(out_ptr + obase, vals, mask=outmask)


def _launch_padflip(x, pv):
    N, C, H, W = x.shape
    out = torch.empty((N, C, H + 4, W + 4), device=x.device, dtype=x.dtype)
    BH = 16
    BW = 16
    grid = (N, C, triton.cdiv(H, BH), triton.cdiv(W, BW))
    _padflip_kernel[grid](x, out, N, C, H, W, pv, BH=BH, BW=BW)
    return out


def _torch_padflip(x, pv):
    p = F.pad(x, (2, 2, 2, 2), value=pv)
    return torch.flip(p, [0, 1])


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.pv = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pv = self.pv
        if not (x.dim() == 4 and x.is_cuda and x.is_contiguous()):
            return _torch_padflip(x, pv)
        return _launch_padflip(x, pv)
