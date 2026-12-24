import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_zeropad_ln_kernel(
    X, Y, W, B,
    N, C, H, Wd, Hp, Wp,
    pad_l, pad_r, pad_t, pad_b,
    eps,
    BLOCK_W: tl.constexpr,
):
    pos = tl.program_id(0)
    n = pos // (C * Hp)
    rem = pos % (C * Hp)
    c = rem // Hp
    ph = rem % Hp

    # source (unpadded) w index; padded w = pw
    pw = tl.arange(0, BLOCK_W)
    w = pw - pad_l
    h = ph - pad_t

    src_ok = (w >= 0) & (w < Wd) & (h >= 0) & (h < H)

    # read the source row (N,C,H,Wd) for this (n,c,h); zero at the W borders
    xrow = ((n * C + c) * H + h) * Wd + w
    vals = tl.load(X + xrow, mask=src_ok, other=0.0)

    # layer norm over the padded last dim (size Wp); zeros contribute 0 to sums
    mean = tl.sum(vals, 0) / Wp
    dv = vals - mean
    var = tl.sum(dv * dv, 0) / Wp
    rstd = 1.0 / tl.sqrt(var + eps)

    wn = tl.load(W + c)
    bn = tl.load(B + c)
    out = dv * rstd * wn + bn

    # write to padded output (N,C,Hp,Wp); zero at the W borders
    yrow = ((n * C + c) * Hp + ph) * Wp + pw
    tl.store(Y + yrow, out, mask=(pw < Wp))


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self.C = num_channels
        self.pad_l = padding[0]
        self.pad_r = padding[1]
        self.pad_t = padding[2]
        self.pad_b = padding[3]
        self.eps = self.layer_norm.eps

    def forward(self, x):
        N, C, H, Wd = x.shape
        Hp = H + self.pad_t + self.pad_b
        Wp = Wd + self.pad_l + self.pad_r
        y = torch.empty((N, C, Hp, Wp), dtype=x.dtype, device=x.device)
        w = self.layer_norm.weight
        b = self.layer_norm.bias

        grid = (N * C * Hp,)
        _fused_zeropad_ln_kernel[grid](
            x, y, w, b,
            N, C, H, Wd, Hp, Wp,
            self.pad_l, self.pad_r, self.pad_t, self.pad_b,
            self.eps,
            BLOCK_W=Wp,
        )
        return y
