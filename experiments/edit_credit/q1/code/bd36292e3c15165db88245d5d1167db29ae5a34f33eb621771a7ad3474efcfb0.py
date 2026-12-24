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
    # DIAGNOSTIC: single masked pad store of the LN affine value on the zero pad.
    #   real (h,w):  ((x - mean) * rstd) * wt + bs      (padded-LN, n = Ho*Wo)
    #   pad  (h,w):  xp = 0  ->  ((0 - mean) * rstd) * wt + bs   == bs when wt == 1
    # Both stores use a rank-2 value and a rank-2 pointer (legal); the only
    # scalar-involving ops are + / - broadcasts, which this NPU Triton supports.
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    hb = tl.arange(0, SHO)
    wb = tl.arange(0, SWO)
    hb0 = hb[:, None]
    wb0 = wb[None, :]

    inmask = (hb0 < H) & (wb0 < W)
    outmask = (hb0 < Ho) & (wb0 < Wo) & (inmask == 0)

    xb = X + b * xsc + c * xsh
    x = tl.load(xb + hb0 * xsw + wb0, mask=inmask, other=0.0).to(tl.float32)

    n = Ho * Wo
    mean = tl.sum(x, 0) / n
    sxx = tl.sum(x * x, 0) / n
    var = sxx - mean * mean
    rstd = tl.math.rsqrt(var + EPS)

    wt = tl.load(Wt + c).to(tl.float32)
    bs = tl.load(Bs + c).to(tl.float32)

    yb = Y + b * ysc + c * ysh
    d = x - mean
    xn = (d * rstd) * wt + bs
    tl.store(yb + hb0 * ysw + wb0, xn, mask=inmask)

    xp = 0.0 - mean
    xnp = (xp * rstd) * wt + bs
    tl.store(yb + hb0 * ysw + wb0, xnp, mask=outmask)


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
            xs[0], xs[2], xs[3], ys[0], ys[2], ys[3],
            B, C, H, W, Ho, Wo, pl, pt, pb, self._eps,
            SHO=SHO, SWO=SWO,
        )
        return out
