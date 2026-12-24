import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rne_round(y):
    # Round-half-to-even for fp32 y, matching torch.round.
    fl = tl.floor(y)
    f = y - fl
    r = tl.where(f > 0.5, fl + 1.0, fl)
    tie = f == 0.5
    even = ((fl + 1.0) % 2.0) == 0.0
    r = tl.where(tie, tl.where(even, fl + 1.0, fl), r)
    return r


@triton.jit
def _pad_round_kernel(
    X,
    OUT,
    N, C, H, W,          # source dims
    H_out, W_out,        # output spatial dims
    pad_l, pad_t,        # left (W) and top (H) padding
    inv,                 # 1 / rounding_divisor
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * C * H_out * W_out
    mask = offs < total

    w = offs % W_out
    tmp = offs // W_out
    h = tmp % H_out
    tmp = tmp // H_out
    c = tmp % C
    n = tmp // C

    sx = w - pad_l
    sy = h - pad_t

    in_bounds = (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H)
    src_flat = ((n * C + c) * H + sy) * W + sx
    src_flat = tl.where(in_bounds, src_flat, 0)

    x = tl.load(X + src_flat, mask=in_bounds & mask, other=0.0)
    r = _rne_round(x * inv) / inv
    tl.store(OUT + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = tuple(pad_width)
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        N, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.pad_width
        rd = self.rounding_divisor
        inv = 1.0 / rd
        H_out = H + pad_t + pad_b
        W_out = W + pad_l + pad_r

        out = torch.empty((N, C, H_out, W_out), device=x.device, dtype=x.dtype)

        BLOCK = 256
        total = N * C * H_out * W_out
        grid = (triton.cdiv(total, BLOCK),)

        _pad_round_kernel[grid](
            x, out,
            N, C, H, W,
            H_out, W_out,
            pad_l, pad_t,
            inv,
            BLOCK=BLOCK,
        )
        return out
