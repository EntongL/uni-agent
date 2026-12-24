import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ln_kernel(
    X, OUT, W, B,
    Hc, Wc, Hp, Wp, C,
    PL, PT,
    eps,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    in_h = h - PT
    in_w = w - PL
    in_hs = in_h[:, None]   # [BH,1]
    in_ws = in_w[None, :]   # [1,BW]
    in_hs2 = in_h[None, :]  # [1,BH]
    in_ws2 = in_w[:, None]  # [BW,1]

    valid_h = (in_h >= 0) & (in_h < Hc)
    valid_w = (in_w >= 0) & (in_w < Wc)
    mask_hw = valid_h[:, None] & valid_w[None, :]      # [BH,BW]
    mask_hw2 = valid_h[None, :] & valid_w[:, None]     # [BW,BH]

    c_idx = tl.arange(0, C)
    c_row = c_idx[:, None, None]   # [C,1,1]
    c_col = c_idx[None, :, None]   # [1,C,1]
    c_col2 = c_idx[None, None, :]  # [1,1,C]

    xbase = X + b * (C * Hc * Wc)

    # 2D load per channel to compute stats along C (axis 0)
    x_off2d = c_row * (Hc * Wc) + in_hs * Wc + in_ws
    m3d = mask_hw[None, :, :]
    x = tl.load(xbase + x_off2d, mask=m3d, other=0.0)  # [C,BH,BW]

    mean = tl.sum(x, axis=0) / C  # [BH,BW]
    xc = x - mean[None, :, :]
    var = tl.sum(xc * xc, axis=0) / C
    rstd = 1.0 / tl.sqrt(var + eps)

    w_off = c_idx * (Hc * Wc) + in_hs2 * Wc + in_ws2
    m_w = (h < Hp) & (w < Wp)
    m_w3d = m_w[:, None, :]
    wv = tl.load(W + w_off, mask=m_w3d, other=0.0)  # [BW,BH,C]
    b_off = c_idx * Hc * Wc + in_hs2 * Wc + in_ws2
    bv = tl.load(B + b_off, mask=m_w3d, other=0.0)  # [BW,BH,C]

    y = xc * wv  # [C,BH,BW] * [BW,BH,C] -> broadcast [C,BH,BW]
    y = y + bv[None, :, :]  # [C,BH,BW]
    y = y * rstd[None, :, :]
    y = tl.trans(y)  # [BH,BW,C]

    obase = OUT + b * (C * Hp * Wp)
    o_off = c_col2 * (Hp * Wp) + h[:, None] * Wp + w[None, :]
    out_mask = (h < Hp) & (w < Wp)
    tl.store(obase + o_off, y, mask=out_mask[:, :, None])


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self._padding = padding  # tuple (left, right, top, bottom)
        self.layer_norm = nn.LayerNorm(num_channels)

    def forward(self, x):
        B, C, Hc, Wc = x.shape
        PL, PR, PT, PB = self._padding
        Hp = Hc + PT + PB
        Wp = Wc + PL + PR
        eps = self.layer_norm.eps
        w = self.layer_norm.weight
        bpar = self.layer_norm.bias
        out = torch.empty((B, C, Hp, Wp), device=x.device, dtype=x.dtype)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (B, triton.cdiv(Hp, BLOCK_H), triton.cdiv(Wp, BLOCK_W))
        _pad_ln_kernel[grid](
            x, out, w, bpar,
            Hc, Wc, Hp, Wp, C,
            PL, PT,
            eps,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
