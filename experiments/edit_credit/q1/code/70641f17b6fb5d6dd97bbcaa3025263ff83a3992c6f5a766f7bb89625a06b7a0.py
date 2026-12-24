import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    X, O,
    N, C, H, W,
    H_out, W_out,
    pad_l, pad_r, pad_t, pad_b,
    divisor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * C * H_out * W_out
    mask = offs < total

    # Decompose flat output index into (n, c, oh, ow)
    ow = offs % W_out
    tmp = offs // W_out
    oh = tmp % H_out
    tmp2 = tmp // H_out
    c = tmp2 % C
    n = tmp2 // C

    # Map output spatial coords to input coords; -1 means padding
    ih = oh - pad_t
    iw = ow - pad_l

    in_bounds = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    in_off = ((n * C + c) * H + ih) * W + iw
    x = tl.load(X + in_off, mask=mask & in_bounds, other=0.0)

    # torch.round is round-half-to-even on the value x/divisor
    q = x / divisor
    fl = tl.floor(q)
    r = q - fl
    sign = tl.where(q >= 0, 1.0, -1.0)
    rnd = tl.where(
        (r > 0.5) | ((r == 0.5) & ((fl % 2) != 0)),
        fl + sign,
        fl,
    )
    y = rnd * divisor
    tl.store(O + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        N, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.pad_width
        H_out = H + pad_t + pad_b
        W_out = W + pad_l + pad_r
        out = torch.empty((N, C, H_out, W_out), dtype=x.dtype, device=x.device)

        BLOCK = 1024
        total = N * C * H_out * W_out
        grid = (triton.cdiv(total, BLOCK),)
        _pad_round_kernel[grid](
            x, out,
            N, C, H, W,
            H_out, W_out,
            pad_l, pad_r, pad_t, pad_b,
            self.rounding_divisor,
            BLOCK=BLOCK,
        )
        return out
