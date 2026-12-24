import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ln(
    x_ptr, out_ptr, w_ptr, b_ptr,
    C, H, W, H_OUT, W_OUT, HW,
    ptop, pleft, pbot,
    eps,
    BLOCK_H: tl.constexpr,
):
    # One program per (n, i) where i enumerates (c, h, w):
    #   c = (n*C + i//HW) % C ; w = i % W ; h = (i//W) % H
    # Loads the length-H_OUT padded source row (contiguous) into a 1D block,
    # runs layer-norm over that row, and stores the transposed (w, h) column.
    n = tl.program_id(0)
    i = tl.program_id(1)
    w = i % W
    h = (i // W) % H
    c = (n * C + i // HW) % C
    col = tl.arange(0, BLOCK_H)
    hmask = col < H_OUT
    src_row = h - ptop
    load_mask = hmask & (src_row >= 0) & (src_row < H)
    base = x_ptr + (n * C + c) * H * W + src_row * W + (w - pleft)
    x = tl.load(base, mask=load_mask, other=0.0)
    mu = tl.sum(x, 0) / H_OUT
    xc = x - mu
    var = tl.sum(xc * xc, 0) / H_OUT
    rstd = 1.0 / tl.sqrt(var + eps)
    wv = tl.load(w_ptr + c)
    bv = tl.load(b_ptr + c)
    y = xc * rstd * wv + bv
    dst_row = h + ptop + col
    store_mask = hmask & (dst_row >= 0) & (dst_row < H_OUT)
    optr = out_ptr + ((n * C + c) * H_OUT + dst_row) * W_OUT + w
    tl.store(optr, y, mask=store_mask)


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
        _pad_ln[(N, HW)](
            x, out, self.layer_norm.weight, self.layer_norm.bias,
            C, H, W, H_OUT, W_OUT, HW,
            self.ptop, self.pleft, self.pbot,
            self.eps,
            BLOCK_H=triton.next_power_of_2(H_OUT),
        )
        return out
