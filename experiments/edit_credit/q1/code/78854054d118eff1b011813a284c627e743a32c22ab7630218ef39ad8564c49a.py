import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ln(
    x_ptr, out_ptr, w_ptr, b_ptr,
    C, H, W, H_OUT, W_OUT, HW,
    ptop, pleft,
    eps,
    BLOCK: tl.constexpr,
):
    # One program per (n, i) where i enumerates (c, h, w):
    #   c = (n*C + i//HW) % C ; w = i % W ; h = (i//W) % H
    #
    # The reference zero-pads, transposes the last two dims, and applies
    # LayerNorm (over C) to each transposed position (n, w, h, c) ->
    # out[n, c, h, w].  For a fixed (n, c, h) the padded width row across w is
    # contiguous, so load it into a length-W_OUT block, normalise, and store
    # the transposed (h, w) row of the output.
    n = tl.program_id(0)
    i = tl.program_id(1)
    w = i % W
    h = (i // W) % H
    c = (n * C + i // HW) % C

    col = tl.arange(0, BLOCK)
    cmask = col < W_OUT
    sr = h - ptop
    # Load padded source row [w-pleft .. w+pright], zero where out of range.
    base = x_ptr + (n * C + c) * H * W + sr * W + (w - pleft)
    x = tl.load(base + col, mask=cmask & (sr >= 0) & (sr < H), other=0.0)

    mu = tl.sum(x, 0) / W_OUT
    xc = x - mu
    var = tl.sum(xc * xc, 0) / W_OUT
    rstd = 1.0 / tl.sqrt(var + eps)
    wv = tl.load(w_ptr + c)
    bv = tl.load(b_ptr + c)
    y = xc * rstd * wv + bv

    # Transposed store: output[n, c, h+ptop+r, w], r in [0, H_OUT).
    dr = h + ptop + col
    optr = out_ptr + ((n * C + c) * H_OUT + dr) * W_OUT + w
    tl.store(optr, y, mask=cmask & (dr >= 0) & (dr < H_OUT))


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = nn.ZeroPad2d(padding)
        self.layer_norm = nn.LayerNorm(num_channels)
        self.eps = 1e-5
        # nn.ZeroPad2d pads (left, right, top, bottom) = (padding[0], padding[1], padding[2], padding[3])
        self.pleft = padding[0]
        self.pright = padding[1]
        self.ptop = padding[2]
        self.pbot = padding[3]

    def forward(self, x):
        N, C, H, W = x.shape
        H_OUT = H + self.ptop + self.pbot
        W_OUT = W + self.pleft + self.pright
        out = torch.empty((N, C, H_OUT, W_OUT), device=x.device, dtype=x.dtype)
        HW = H * W
        block = triton.next_power_of_2(max(H_OUT, W_OUT))
        _pad_ln[(N, HW)](
            x, out, self.layer_norm.weight, self.layer_norm.bias,
            C, H, W, H_OUT, W_OUT, HW,
            self.ptop, self.pleft,
            self.eps,
            BLOCK=block,
        )
        return out
