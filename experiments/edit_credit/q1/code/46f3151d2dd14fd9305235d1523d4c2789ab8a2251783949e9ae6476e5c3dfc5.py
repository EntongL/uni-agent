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
        q = x / divisor
        # replicate torch.round (round-half-to-even) exactly.
        trunc = q.to(tl.int32)              # truncation toward zero
        is_odd = (trunc % 2) != 0
        adj = tl.where(q >= 0.0, 0.5, -0.5)
        adj = tl.where(is_odd, 0.0, adj)   # odd int part -> shift by 0 (no-op)
        rint = (q + adj).to(tl.int32)
        y = rint.to(x.dtype) * divisor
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
