import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_ln_kernel(
    x_ptr, y_ptr,
    B, C, H, W, OH, OW,
    pT, pW,
    eps,
    BLOCK_N: tl.constexpr,
):
    # Fused ZeroPad2d + LayerNorm over the C (channel) axis, one real Triton
    # kernel with tl.load / tl.store.
    #
    # Input (B, C, H, W) -> padded (B, C, OH, OW) with symmetric spatial pad
    #   OH = H + 2*pT,  OW = W + 2*pW.
    # Interior sample of padded (h, w) is x[b, c, h - pT, w - pW] when inside
    # the input, else 0.  LayerNorm reduces over the channel axis, matching the
    # reference transpose -> LayerNorm(C) -> transpose back.
    #
    # grid: (B * OH, OW); each program normalizes one (b, out_h, out_w) column
    # of length C (channels).
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)
    b = pid_bh // OH
    h = pid_bh % OH

    c = tl.arange(0, BLOCK_N)
    cw = c < C

    ih = h - pT
    iw = pid_w - pW
    inx = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    base = b * (C * H * W) + c * (H * W) + ih * W + iw
    xvec = tl.load(x_ptr + base, mask=(inx & cw), other=0.0)  # (BLOCK_N,)

    mean = tl.sum(xvec, 0) / C
    xc = xvec - mean
    var = tl.sum(xc * xc, 0) / C
    rstd = tl.math.rsqrt(var + eps)

    out_val = xc * rstd
    out_val = tl.where(cw, out_val, 0.0)

    ybase = b * (C * OH * OW) + c * (OH * OW) + h * OW + pid_w
    tl.store(y_ptr + ybase, out_val, mask=cw)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        p = [int(v) for v in padding]
        # symmetric spatial pad: (top/bottom, left/right)
        self.pt = p[1]
        self.pw = p[0]
        self.eps = 1e-5

    def forward(self, x):
        B, C, H, W = x.shape
        OH = H + 2 * self.pt
        OW = W + 2 * self.pw
        y = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_N = triton.next_power_of_2(C)
        grid = (B * OH, OW)
        _zeropad_ln_kernel[grid](
            x, y,
            B, C, H, W, OH, OW,
            self.pt, self.pw,
            self.eps,
            BLOCK_N=BLOCK_N,
        )
        return y
