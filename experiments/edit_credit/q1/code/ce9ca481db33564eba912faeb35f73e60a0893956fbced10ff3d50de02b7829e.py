import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    X, Y,
    N, C, H, W,
    PL, PR, PT, PB,
    DIV,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // (C * H * W)
    rem = pid % (C * H * W)
    c = rem // (H * W)
    rem2 = rem % (H * W)
    h = rem2 // W
    w = rem2 % W

    # source coordinates (inverse of padding: pad_width=(PL,PR,PT,PB))
    src_w = w - PL
    src_h = h - PT

    in_bounds = (src_w >= 0) & (src_w < W) & (src_h >= 0) & (src_h < H)

    offs = n * C * H * W + c * H * W + src_h * W + src_w
    mask = in_bounds
    val = tl.load(X + offs, mask=mask, other=0.0)
    q = val / DIV
    # torch.round = round half to even
    f = tl.floor(q)
    frac = q - f
    even = (f * 2.0).to(tl.int32) % 2 == 0
    rounded = tl.where(frac < 0.5, f, tl.where(frac > 0.5, f + 1.0, tl.where(even, f, f + 1.0)))
    val = rounded * DIV
    tl.store(Y + pid, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        N, C, H, W = x.shape
        PL, PR, PT, PB = self.pad_width
        DIV = float(self.rounding_divisor)

        out_H = H + PT + PB
        out_W = W + PL + PR
        out = torch.empty((N, C, out_H, out_W), device=x.device, dtype=x.dtype)

        total = N * C * out_H * out_W
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _pad_round_kernel[grid](
            x, out,
            N, C, H, W,
            PL, PR, PT, PB,
            DIV,
            BLOCK=BLOCK,
        )
        return out
