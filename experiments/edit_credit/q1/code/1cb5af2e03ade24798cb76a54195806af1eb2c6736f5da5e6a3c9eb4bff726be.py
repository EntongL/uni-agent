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
    BLOCK_C: tl.constexpr,
    BLOCK_W: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    nCH = N * C * Hp

    for pos in tl.range(pid * TILE, (pid + 1) * TILE):
        if pos >= nCH:
            continue
        n = pos // (C * Hp)
        rem = pos % (C * Hp)
        c = rem // Hp
        ph = rem % Hp

        # padded w index and whether it maps into the source (w = pw - pad_l in [0,Wd))
        pw = tl.arange(0, BLOCK_W)
        w = pw - pad_l
        src_ok = (pw < Wp) & (w >= 0) & (w < Wd)

        # padded value (zero outside the original footprint)
        xptr = X + ((n * C + c) * Hp + ph) * Wp + pw
        vals = tl.load(xptr, mask=src_ok, other=0.0)

        mean = tl.sum(vals, 0) / Wp
        dv = vals - mean
        var = tl.sum(dv * dv, 0) / Wp
        rstd = 1.0 / tl.sqrt(var + eps)

        wn = tl.load(W + c)
        bn = tl.load(B + c)
        out = dv * rstd * wn + bn

        # store to the output (which keeps the padded H/W extent); zero at borders
        yptr = Y + ((n * C + c) * Hp + ph) * Wp + pw
        tl.store(yptr, out, mask=(pw < Wp))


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

        nCH = N * C * Hp
        TILE = 32
        grid = (triton.cdiv(nCH, TILE),)
        _fused_zeropad_ln_kernel[grid](
            x, y, w, b,
            N, C, H, Wd, Hp, Wp,
            self.pad_l, self.pad_r, self.pad_t, self.pad_b,
            self.eps,
            BLOCK_C=C, BLOCK_W=Wp, TILE=TILE,
        )
        return y
