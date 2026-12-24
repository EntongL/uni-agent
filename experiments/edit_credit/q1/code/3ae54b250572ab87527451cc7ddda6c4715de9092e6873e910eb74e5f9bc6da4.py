import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zpad_ln_kernel(
    Xp, Wp, Bp, Op,
    NCHW, C, Hp, Wp_,
    H, W,
    pl, pt,
    eps,
    BLOCK_C: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)   # output row
    pid_w = tl.program_id(1)   # output col
    pid_b = tl.program_id(2)

    oc = tl.arange(0, BLOCK_C)
    ow = tl.arange(0, BLOCK_W)

    # Standard ZeroPad2d convention: out_h = in_h + pt + pb, out_w = in_w + pl + pr,
    # with left/top offsets (pl, pt) locating the original data inside the padded
    # frame.  In output coordinates the original data occupies rows [pt, pt+H) and
    # cols [pl, pl+W); outside that region the padded input is 0.
    h_in = pid_h - pt
    w_in = pid_w - pl
    valid = (oc[:, None] < C) & (h_in >= 0) & (h_in < H) & (w_in[None, :] >= 0) & (w_in[None, :] < W)

    x_ptr = Xp + (pid_b * NCHW) + oc[:, None] * (Hp * Wp_) + h_in * Wp_ + w_in[None, :]
    x = tl.load(x_ptr, mask=valid, other=0.0)

    xsum = tl.sum(x, 1)
    xsum2 = tl.sum(x * x, 1)
    mean = xsum / C
    var = xsum2 / C - mean * mean
    rstd = tl.rsqrt(var + eps)

    wt = tl.load(Wp + oc, mask=oc < C, other=0.0)
    bt = tl.load(Bp + oc, mask=oc < C, other=0.0)

    y = (x - mean[:, None]) * rstd[:, None] * wt[:, None] + bt[:, None]

    o_ptr = Op + (pid_b * NCHW) + oc[:, None] * (Hp * Wp_) + pid_h * Wp_ + pid_w
    tl.store(o_ptr, y, mask=(oc[:, None] < C) & (pid_w < Wp_) & (pid_h < Hp))


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = tuple(padding)
        self.eps = 1e-5
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        pl, pt, pr, pb = self.padding
        self.pl = pl
        self.pt = pt
        self.pr = pr
        self.pb = pb

    def forward(self, x):
        dev = x.device
        dtype = x.dtype
        B, C, H, W = x.shape
        pl, pt, pr, pb = self.padding
        Hp = H + pt + pb
        Wp_ = W + pl + pr
        NCHW = C * Hp * Wp_

        out = torch.empty((B, C, Hp, Wp_), device=dev, dtype=dtype)

        w = self.weight.to(dtype)
        b = self.bias.to(dtype)

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_W = triton.next_power_of_2(Wp_)
        grid = (Hp, Wp_, B)
        _zpad_ln_kernel[grid](
            x, w, b, out,
            NCHW, C, Hp, Wp_,
            H, W,
            pl, pt,
            self.eps,
            BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W,
        )
        return out
