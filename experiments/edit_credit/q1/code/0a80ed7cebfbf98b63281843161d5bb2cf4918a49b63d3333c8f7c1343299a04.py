import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ln_kernel(X, Wt, Bs, Y,
                   xsc, xsh, xsw,
                   ysc, ysh, ysw,
                   B, C,
                   H, W, Ho, Wo,
                   pl, pt, pb,
                   EPS,
                   SHO: tl.constexpr,
                   SWO: tl.constexpr):
    # One program per (b, c) plane.  Fuses ZeroPad2d + LayerNorm.
    #
    # Reference (NCHW):  pad -> transpose(1,-1) -> LN (normalized over the last
    # spatial dim, affine over the channel dim) -> transpose(1,-1).  Equivalently
    # the padded output is  out = ZeroPad2d( LN(x) )  i.e. the real H x W block
    # holds the LN-normalized value and every padding slot is exactly 0.
    #   mean = (sum over H*W of x) / (H*W)
    #   var  = (sum over H*W of x^2) / (H*W) - mean^2
    #   out[b,c,h,w] = ((x - mean) * rstd) * wt + bs     (real)
    #   out[b,c,h,w] = 0                                 (padding)
    # All per-element arithmetic uses the row-major scalar-mul / scalar-sum form
    # (no rank-0 scalar is broadcast into a rank-2 tensor through * or /); the
    # padding ring is written with a single masked store of the constant 0.
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    hb = tl.arange(0, SHO)
    wb = tl.arange(0, SWO)
    hb0 = hb[:, None]
    wb0 = wb[None, :]

    inmask = (hb0 < H) & (wb0 < W)

    # ---- load the real H x W block (0 outside so padded rows sum to 0) ----
    xb = X + b * xsc + c * xsh
    x = tl.load(xb + hb0 * xsw + wb0, mask=inmask, other=0.0).to(tl.float32)

    # ---- statistics over the real block ----
    n = H * W
    mean = tl.sum(x, 0) / n
    sxx = tl.sum(x * x, 0) / n
    var = sxx - mean * mean
    rstd = tl.math.rsqrt(var + EPS)

    wt = tl.load(Wt + c).to(tl.float32)
    bs = tl.load(Bs + c).to(tl.float32)

    # ---- LN over the real block: ((x - mean) * rstd) * wt + bs ----
    d = x - mean
    xn = (d * rstd) * wt + bs
    yb = Y + b * ysc + c * ysh
    tl.store(yb + hb0 * ysw + wb0, xn, mask=inmask)

    # ---- padding ring is exactly 0 (single masked scalar add, no scalar ops) ----
    outmask = (hb0 < Ho) & (wb0 < Wo) & (inmask == 0)
    tl.store(yb + hb0 * ysw + wb0, 0.0, mask=outmask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self._C = num_channels
        self._pl = padding[0]
        self._pr = padding[1]
        self._pt = padding[2]
        self._pb = padding[3]
        self._eps = float(self.layer_norm.eps)

    def forward(self, x):
        B, C, H, W = x.shape
        pl, pr, pt, pb = self._pl, self._pr, self._pt, self._pb
        Ho = H + pt + pb
        Wo = W + pl + pr

        out = torch.empty((B, C, Ho, Wo), device=x.device, dtype=x.dtype)

        xs = x.stride()
        ys = out.stride()
        SHO = triton.next_power_of_2(Ho)
        SWO = triton.next_power_of_2(Wo)

        _pad_ln_kernel[(B * C,)](
            x, self.layer_norm.weight, self.layer_norm.bias, out,
            xs[0], xs[2], xs[3],
            ys[0], ys[2], ys[3],
            B, C,
            H, W, Ho, Wo,
            pl, pt, pb,
            self._eps,
            SHO=SHO,
            SWO=SWO,
        )
        return out
