import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zpad_ln_kernel(
    Xp, Wp, Bp, Op,
    NCHW, C, Hp, Wp_,
    H, W,
    eps,
    BLOCK_C: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_b = tl.program_id(2)

    oc = tl.arange(0, BLOCK_C)
    ow = tl.arange(0, BLOCK_W)

    # Output coords that fall inside the original (H x W) region are valid
    # for reading x; anything outside must read 0 (zero-pad region).
    xh = tl.where((pid_h >= 0) & (pid_h < H), pid_h, 0)
    xw = tl.where((pid_w >= 0) & (pid_w < W), pid_w, 0)
    inside_h = (pid_h >= 0) & (pid_h < H)
    inside_w = (pid_w >= 0) & (pid_w < W)
    valid = (oc[:, None] < C) & inside_h & inside_w

    x_ptr = Xp + (pid_b * NCHW) + oc[:, None] * (Hp * Wp_) + xh * Wp_ + xw
    x = tl.load(x_ptr, mask=valid, other=0.0)

    xsum = tl.sum(x, 1)
    xsum2 = tl.sum(x * x, 1)
    mean = xsum / C
    var = xsum2 / C - mean * mean
    rstd = tl.rsqrt(var + eps)

    wt = tl.load(Wp + oc, mask=oc < C, other=0.0)
    bt = tl.load(Bp + oc, mask=oc < C, other=0.0)

    y = (x - mean[:, None]) * rstd[:, None] * wt[:, None] + bt[:, None]
    y = tl.where(ow[None, :] < Wp_, y, 0.0)

    o_ptr = Op + (pid_b * NCHW) + oc[:, None] * (Hp * Wp_) + pid_h * Wp_ + pid_w
    tl.store(o_ptr, y, mask=(oc[:, None] < C) & (ow[None, :] < Wp_))


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = tuple(padding)
        self.eps = 1e-5
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        # Resolve the true ZeroPad2d output height/width (handles non-symmetric
        # padding exactly as nn.ZeroPad2d does) via a tiny 1x1x1x1 probe.
        probe = torch.zeros(1, num_channels, 1, 1)
        p = nn.ZeroPad2d(self.padding)(probe)
        self.out_h = p.shape[2]
        self.out_w = p.shape[3]

    def forward(self, x):
        dev = x.device
        dtype = x.dtype
        B, C, H, W = x.shape
        Hp = self.out_h
        Wp_ = self.out_w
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
            self.eps,
            BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W,
        )
        return out
