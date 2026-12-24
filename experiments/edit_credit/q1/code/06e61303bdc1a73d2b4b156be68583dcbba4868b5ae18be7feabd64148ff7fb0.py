import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fuse_pad_ln_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    C, W, H,
    pad_l, pad_t,
    Wp, Hp,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    row0 = tl.program_id(0) * ROWS
    offs_r = row0 + tl.arange(0, ROWS)
    offs_c = tl.arange(0, COLS)

    r = offs_r % C
    col = offs_r // C
    w = col - pad_l
    h = r - pad_t
    inside = (w >= 0) & (w < W) & (h >= 0) & (h < H)

    b = offs_r // (C * Wp)
    c = offs_r % C

    row_base = ((b * C + c) * W + w) * H + h

    xm = offs_c < Wp
    m = inside[:, None] & xm[None, :]

    x = tl.load(x_ptr + row_base[:, None] + offs_c[None, :], mask=m, other=0.0)
    x = tl.where(m, x, 0.0)

    mean = tl.sum(x, 1) / Wp
    m2 = tl.sum(x * x, 1) / Wp
    var = tl.maximum(m2 - mean * mean, 0.0)
    rstd = 1.0 / tl.sqrt(var + 1e-5)

    wt = tl.load(weight_ptr + c)
    bs = tl.load(bias_ptr + c)

    y = (x - mean[:, None]) * rstd[:, None] * wt[:, None] + bs[:, None]
    y = tl.where(m, y, 0.0)

    out_idx = offs_r[:, None] * Wp + offs_c[None, :]
    tl.store(out_ptr + out_idx, y, mask=xm[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = tuple(padding)
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        B, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.padding
        Wp = W + pad_l + pad_r
        Hp = H + pad_t + pad_b
        out = torch.empty((B, C, Hp, Wp), device=x.device, dtype=x.dtype)

        cols = 128
        while cols > Wp:
            cols = cols // 2
        if cols < 16:
            cols = 16
        rows = 4

        total_rows = B * C * Wp * Hp
        grid = (total_rows // rows, 1)
        _fuse_pad_ln_kernel[grid](
            x, out, self.weight, self.bias,
            C, W, H,
            pad_l, pad_t,
            Wp, Hp,
            ROWS=rows, COLS=cols,
        )
        return out
