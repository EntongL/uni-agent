import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zpad_ln_kernel(
    Xp, Wp, Bp, Op,
    C, Hp, Wp_, H, W,
    pl, pt, pr, pb,
    eps,
    BLOCK_C: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one (b, c, h_out) row of the padded tensor.
    # Row length is Wp_ (padded width). ZeroPad2d fills with 0; LayerNorm is
    # applied over that whole padded spatial row (length Wp_), matching the
    # reference which transposes (B,C,H,Wp_) -> (B,H,Wp_,C) and normalizes over
    # the Wp_ dim.
    pid_h = tl.program_id(0)   # padded output row
    pid_c = tl.program_id(1)   # channel
    pid_b = tl.program_id(2)   # batch

    w = tl.arange(0, BLOCK_W)
    in_h = pid_h - pt
    in_w = w - pl
    inside = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W) & (w < Wp_)

    base = pid_b * (C * Hp * Wp_) + pid_c * (Hp * Wp_) + in_h * Wp_ + in_w
    xv = tl.load(Xp + base, mask=inside, other=0.0)

    # mean/var over the full padded row length Wp_
    row_sum = tl.sum(xv, 0)
    row_sum2 = tl.sum(xv * xv, 0)
    mean = row_sum / Wp_
    var = row_sum2 / Wp_ - mean * mean
    rstd = tl.rsqrt(var + eps)

    wt = tl.load(Wp + pid_c)
    bt = tl.load(Bp + pid_c)

    y = (xv - mean) * rstd * wt + bt

    o_base = pid_b * (C * Hp * Wp_) + pid_c * (Hp * Wp_) + pid_h * Wp_ + w
    tl.store(Op + o_base, y, mask=(w < Wp_))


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

        out = torch.empty((B, C, Hp, Wp_), device=dev, dtype=dtype)

        w = self.weight.to(dtype)
        b = self.bias.to(dtype)

        BLOCK_W = triton.next_power_of_2(Wp_)
        grid = (Hp, C, B)
        _zpad_ln_kernel[grid](
            x, w, b, out,
            C, Hp, Wp_, H, W,
            pl, pt, pr, pb,
            self.eps,
            BLOCK_C=1, BLOCK_W=BLOCK_W,
        )
        return out
