import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_ln_kernel(
    X, W_, B_, OUT,
    C, H, Wd, C2, H2, W2,
    pl, pt,
    eps,
):
    b = tl.program_id(0)
    w = tl.program_id(1)

    cc = tl.arange(0, C2)
    hh = tl.arange(0, H2)

    ch = cc - pl
    valid_ch = (ch >= 0) & (ch < C)
    chc = tl.where(valid_ch, ch, 0)

    # gather X[b, ch, hh, w]:  X + ((b*C + ch)*H + hh)*Wd + w
    xbase = (b * C) * H * Wd + w
    base = xbase + chc[None, :].to(tl.int64) * (H * Wd)
    x = tl.load(X + base + hh[:, None].to(tl.int64) * Wd)          # (H2, C2)
    x = tl.where(valid_ch[None, :], x, 0.0)

    # LayerNorm over the padded-channel dim (C2) at each spatial (b,h,w)
    mean = tl.sum(x, 1) / C2                                       # (H2,)
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, 1) / C2                                  # (H2,)
    rstd = tl.rsqrt(var + eps)

    wv = tl.load(W_ + cc)
    bv = tl.load(B_ + cc)

    y = xc * rstd[:, None] * wv[None, :] + bv[None, :]             # (H2, C2)

    ob = (b * H2 + w) * C2
    base_o = ob + hh[:, None].to(tl.int64) * (W2 * C2)
    tl.store(OUT + base_o + cc[None, :], y)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = tuple(padding)
        self.layer_norm = nn.LayerNorm(num_channels)

    def forward(self, x):
        pl, pr, pt, pb = self.padding
        C = x.shape[1]
        H = x.shape[2]
        Wd = x.shape[3]
        B = x.shape[0]
        C2 = C + pl + pr
        H2 = H + pt + pb
        W2 = Wd + pl + pr

        out = torch.empty((B, H2, W2, C2), device=x.device, dtype=x.dtype)

        w = self.layer_norm.weight
        b = self.layer_norm.bias
        eps = self.layer_norm.eps

        grid = (B, W2)
        _zeropad_ln_kernel[grid](
            x, w, b, out,
            C, H, Wd, C2, H2, W2,
            pl, pt,
            eps,
        )
        return out.permute(0, 3, 1, 2)


# Define the size of the input tensor
batch_size = 16
height, width = 32, 32
num_channels = 3
padding = (1, 2, 1, 2)


def get_inputs():
    x = torch.randn(batch_size, num_channels, height, width)
    return [x]


def get_init_inputs():
    return [num_channels, padding]
