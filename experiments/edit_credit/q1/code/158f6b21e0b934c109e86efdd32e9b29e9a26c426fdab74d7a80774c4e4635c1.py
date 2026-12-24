import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _padln_kernel(xp, Wp, bp, op,
                  H, W,
                  pl, pr, pt, pb,
                  Hp, Wp_,
                  C: tl.constexpr):
    # Reference:
    #   x = ZeroPad2d((pl, pr, pt, pb))(x)          # N,C,H,W -> N,C,Hp,Wp
    #   x = x.transpose(1, -1)                      # N,Wp,Hp,C
    #   x = LayerNorm(C)(x)                         # LN over last dim (C)
    #   x = x.transpose(1, -1)                      # N,C,Hp,Wp
    # out[n, c, i, j] = LN over c of padded[n, c, i, j].
    # padded[n, c, i, j] = x[n, c, i-pt, j-pl] when interior else 0.
    # interior when pt<=i<H+pt and pl<=j<W+pl.

    n = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)

    offs = tl.arange(0, C)
    kmask = offs < C

    interior = (i >= pt) & (i < H + pt) & (j >= pl) & (j < W + pl)

    si = i - pt
    sj = j - pl
    base = n * (C * H * W) + si * W + sj + offs * (H * W)
    val = tl.load(xp + base, mask=kmask & interior, other=0.0)

    # numerically stable two-pass variance (avoid E[x^2]-E[x]^2 cancellation)
    mean = tl.sum(val, 0) / C
    d = val - mean
    var = tl.sum(d * d, 0) / C
    rstd = 1.0 / tl.sqrt(var + 1e-5)

    w = tl.load(Wp + offs, mask=kmask, other=0.0)
    bb = tl.load(bp + offs, mask=kmask, other=0.0)
    y = d * rstd * w + bb

    optr = op + n * (C * Hp * Wp_) + offs * (Hp * Wp_) + i * Wp_ + j
    tl.store(optr, y, mask=kmask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self.num_channels = num_channels
        self.pad = padding

    def forward(self, x):
        N, C, H, W = x.shape
        pl, pr, pt, pb = self.pad
        Hp = H + pt + pb
        Wp_ = W + pl + pr
        x = x.npu()
        Wt = self.layer_norm.weight.npu()
        b = self.layer_norm.bias.npu()
        out = torch.empty((N, C, Hp, Wp_), dtype=x.dtype, device=x.device)
        _padln_kernel[(N, Hp, Wp_)](
            x, Wt, b, out,
            H, W,
            pl, pr, pt, pb,
            Hp, Wp_,
            C=C)
        return out
