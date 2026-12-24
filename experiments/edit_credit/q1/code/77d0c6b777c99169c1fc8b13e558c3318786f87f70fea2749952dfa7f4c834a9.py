import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    X, Y,
    N, C, H, W,
    P_left, P_right, P_top, P_bottom,
    divisor,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = N * (H + P_top + P_bottom) * (W + P_left + P_right)

    for base in tl.range(pid, total, nprog):
        # decode padded (n, h, w)
        ww = base % (W + P_left + P_right)
        rest = base // (W + P_left + P_right)
        hh = rest % (H + P_top + P_bottom)
        nn_ = rest // (H + P_top + P_bottom)

        # reflect padding index for spatial coords
        hi = hh - P_top
        if hi < 0:
            hi = -hi
        if hi >= H:
            hi = 2 * H - 1 - hi
        wi = ww - P_left
        if wi < 0:
            wi = -wi
        if wi >= W:
            wi = 2 * W - 1 - wi

        xbase = ((nn_ * C) * H + hi) * W + wi
        ybase = ((nn_ * C) * (H + P_top + P_bottom) + hh) * (W + P_left + P_right) + ww

        offs = tl.arange(0, TILE)
        mask = offs < C
        x = tl.load(X + xbase + offs, mask=mask, other=0.0)

        # integer arithmetic path: q = x / divisor, then round(q) * divisor.
        # For divisor = 0.5 this is exact: q = floor(x)*2, frac = 2*(x - floor(x)).
        fp = tl.floor(x)
        k = (fp * (2.0 / divisor)).to(tl.int32)          # integer part of q
        frac = (x - fp) * (2.0 / divisor)                # fractional part of q
        # torch.round: half-to-even on the integer q
        r = tl.where(frac < 0.5, k,
                     tl.where(frac > 0.5, k + 1,
                              tl.where((k % 2) == 0, k, k + 1))).to(x.dtype)
        y = r * divisor
        tl.store(Y + ybase + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = list(pad_width)
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        N, C, H, W = x.shape
        pl, pr, pt, pb = self.pad_width
        y = torch.empty((N, C, H + pt + pb, W + pl + pr),
                        dtype=x.dtype, device=x.device)
        grid = (256,)
        _pad_round_kernel[grid](
            x, y, N, C, H, W, pl, pr, pt, pb, self.rounding_divisor,
            TILE=triton.next_power_of_2(C),
        )
        return y
