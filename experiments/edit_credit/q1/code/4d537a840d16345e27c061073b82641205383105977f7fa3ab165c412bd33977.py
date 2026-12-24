import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_ln_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    B, C, H, W, OH, OW,
    pL, pT, pR, pB,
    eps,
    BLOCK_N: tl.constexpr,
):
    # grid: (B*OH, OW). Each program handles one (batch, out_h, out_w) column
    # of length C (channels) and reduces over C for LayerNorm.
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)
    b = pid_bh // OH
    h = pid_bh % OH

    c = tl.arange(0, BLOCK_N)
    cw = c < C

    # padded input row aligned with output row h: ih = h - pT
    ih = h - pT
    row_valid = (ih >= 0) & (ih < H)

    base = b * (C * H * W) + c * (H * W) + (ih * W) + pid_w
    xvec = tl.load(x_ptr + base, mask=(row_valid & cw), other=0.0)  # (BLOCK_N,)

    mean = tl.sum(xvec, 0) / C
    xc = xvec - mean
    var = tl.sum(xc * xc, 0) / C
    rstd = tl.math.rsqrt(var + eps)

    wt = tl.load(w_ptr + c, mask=cw, other=0.0)
    bt = tl.load(b_ptr + c, mask=cw, other=0.0)

    out_val = (xc * rstd) * wt + bt          # (BLOCK_N,)
    out_val = tl.where(cw, out_val, 0.0)
    out_val = tl.where((pid_w < pL) | (pid_w >= pL + W), 0.0, out_val)

    ybase = b * (C * OH * OW) + c * (OH * OW) + (h * OW) + pid_w
    tl.store(y_ptr + ybase, out_val, mask=cw)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.pL = int(padding[0]); self.pT = int(padding[1])
        self.pR = int(padding[2]); self.pB = int(padding[3])
        self.eps = 1e-5
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        B, C, H, W = x.shape
        OH = H + self.pT + self.pB
        OW = W + self.pL + self.pR
        y = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_N = triton.next_power_of_2(C)
        grid = (B * OH, OW)
        _zeropad_ln_kernel[grid](
            x, self.weight, self.bias, y,
            B, C, H, W, OH, OW,
            self.pL, self.pT, self.pR, self.pB,
            self.eps,
            BLOCK_N=BLOCK_N,
        )
        return y
