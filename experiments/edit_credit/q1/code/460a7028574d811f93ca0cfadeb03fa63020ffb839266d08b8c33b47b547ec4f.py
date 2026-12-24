import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zpad_ln_kernel(
    Xp, Wp, Bp, Op,
    NCHW, C, Hp, Wp_,
    PL, PT, PR, PB,
    eps,
    BLOCK_C: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_b = tl.program_id(2)

    h = pid_h + PT
    ow = tl.arange(0, BLOCK_W)
    w = ow + PL
    oc = tl.arange(0, BLOCK_C)

    x_ptr = Xp + (pid_b * NCHW) + oc[:, None] * (Hp * Wp_) + h * Wp_ + w[None, :]
    x = tl.load(x_ptr, mask=(oc[:, None] < C) & (w[None, :] < Wp_), other=0.0)

    xsum = tl.sum(x, 1)
    xsum2 = tl.sum(x * x, 1)
    mean = xsum / C
    var = xsum2 / C - mean * mean
    rstd = tl.rsqrt(var + eps)

    wt = tl.load(Wp + oc, mask=oc < C, other=0.0)
    bt = tl.load(Bp + oc, mask=oc < C, other=0.0)

    y = (x - mean[:, None]) * rstd[:, None] * wt[:, None] + bt[:, None]
    y = tl.where(w[None, :] < Wp_, y, 0.0)

    o_ptr = Op + (pid_b * NCHW) + oc[:, None] * (Hp * Wp_) + h * Wp_ + w[None, :]
    tl.store(o_ptr, y, mask=(oc[:, None] < C) & (w[None, :] < Wp_))


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = tuple(padding)
        self.eps = 1e-5
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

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
            pl, pt, pr, pb,
            self.eps,
            BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W,
        )
        return out
