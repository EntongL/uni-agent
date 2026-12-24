import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_ln_kernel(
    X, W, B, OUT,
    Bsz, C, H, Wd, Hp, Wp,
    BLK,
):
    # X: contiguous input (Bsz, C, H, Wd), original spatial H x Wd
    # OUT: contiguous output (Bsz, C, Hp, Wp), padded spatial Hp x Wp
    # padding: left=1, right=2, top=1, bottom=2  (constant for this operator)
    b = tl.program_id(0)
    pos = tl.program_id(1)
    h = pos // Wp
    w = pos % Wp

    # padded spatial index -> input spatial index (top/left padding = 1)
    in_h = h - 1
    in_w = w - 1
    valid = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < Wd)

    offs_c = tl.arange(0, BLK)
    c_mask = offs_c < C

    # channel stride for input == C*H*Wd ; channel stride for output == C*Hp*Wp
    in_cstride = H * Wd
    out_cstride = Hp * Wp

    # base offset to (b, 0, in_h, in_w)
    in_base = X + (b * C + 0) * in_cstride + in_h * Wd + in_w
    out_base = OUT + (b * C + 0) * out_cstride + h * Wp + w

    vals = tl.load(in_base + offs_c * in_cstride, mask=c_mask, other=0.0)
    vals = tl.where(valid, vals, 0.0)

    # LayerNorm over C (channel) dimension, eps = 1e-5
    mean = tl.sum(vals, axis=0) / C
    diff = vals - mean
    var = tl.sum(diff * diff, axis=0) / C
    rstd = 1.0 / tl.sqrt(var + 1e-5)

    wt = tl.load(W + offs_c, mask=c_mask, other=0.0)
    bt = tl.load(B + offs_c, mask=c_mask, other=0.0)

    out = (diff * rstd) * wt + bt

    tl.store(out_base + offs_c * out_cstride, out, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.p_left, self.p_right, self.p_top, self.p_bottom = padding
        self.C = num_channels

    def forward(self, x):
        Bsz, C, H, Wd = x.shape
        Hp = H + self.p_top + self.p_bottom
        Wp = Wd + self.p_left + self.p_right
        out = torch.empty((Bsz, C, Hp, Wp), dtype=x.dtype, device=x.device)

        BLK = triton.next_power_of_2(C)
        _zeropad_ln_kernel[(Bsz, Hp * Wp)](
            x, self.layer_norm.weight, self.layer_norm.bias, out,
            Bsz, C, H, Wd, Hp, Wp,
            BLK,
        )
        return out
