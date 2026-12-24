import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _padln_kernel(xp, Wp, bp, op,
                  Hc, Wc, C_, Hp, Wp_,
                  BLK: tl.constexpr):
    # grid (N, Hp, Wp_).  LayerNorm normalizes over the channel axis (dim 1).
    # ZeroPad2d(1,2,1,2): left=1,right=2,top=1,bottom=2 -> out[n,k,i,j]
    # = f(x[n, k-1, i-1, j-1]); invalid source (or k in {0,C}) is 0.
    n = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)

    offs = tl.arange(0, BLK)
    kmask = offs < BLK

    # per-program interior guard: plain python ints, no tensor ops
    guard = (i >= 1) and (i < Hc) and (j >= 1) and (j < Wc)
    chanmask = (offs >= 1) & (offs < C_)
    if guard:
        valid = kmask & chanmask
        val = tl.load(xp + n * (BLK * Hc * Wc) + (i - 1) * Wc + (j - 1) + (offs - 1) * (Hc * Wc),
                      mask=valid, other=0.0)
    else:
        val = tl.zeros((BLK,), dtype=xp.dtype.element_ty)

    m = tl.sum(val, 0)
    m2 = tl.sum(val * val, 0)
    mean = m / BLK
    var = m2 / BLK - mean * mean
    rstd = 1.0 / tl.sqrt(var + 1e-5)

    w = tl.load(Wp + offs, mask=kmask, other=0.0)
    bb = tl.load(bp + offs, mask=kmask, other=0.0)
    y = (val - mean) * rstd * w + bb

    optr = op + n * (BLK * Hp * Wp_) + offs * (Hp * Wp_) + i * Wp_ + j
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
        C_ = C + 2
        x = x.npu()
        W = self.layer_norm.weight.npu()
        b = self.layer_norm.bias.npu()
        out = torch.empty((N, C_, Hp, Wp_), dtype=x.dtype, device=x.device)
        _padln_kernel[(N, Hp, Wp_)](
            x, W, b, out,
            H, W, C_, Hp, Wp_,
            BLK=C_)
        return out
