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
    i = pid // (H * W)
    r = pid % (H * W)
    h = r // W
    w = r % W

    # reflect padding index for spatial coords
    hi = h - P_top
    wi = w - P_left
    if hi < 0:
        hi = -hi
    if hi >= H:
        hi = 2 * H - 1 - hi
    if wi < 0:
        wi = -wi
    if wi >= W:
        wi = 2 * W - 1 - wi

    base = ((i * C) * H + hi) * W + wi
    offs = tl.arange(0, TILE)
    mask = offs < C
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    q = x / divisor
    y = tl.where(q >= 0.0,
                 (q + 0.5).to(tl.int32),
                 (q - 0.5).to(tl.int32)).to(x.dtype) * divisor
    tl.store(Y + ((i * C) * H + h) * W + w + offs, y, mask=mask)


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
        grid = (N * (H + pt + pb) * (W + pl + pr),)
        _pad_round_kernel[grid](
            x, y, N, C, H, W, pl, pr, pt, pb, self.rounding_divisor,
            TILE=triton.next_power_of_2(C),
        )
        return y
