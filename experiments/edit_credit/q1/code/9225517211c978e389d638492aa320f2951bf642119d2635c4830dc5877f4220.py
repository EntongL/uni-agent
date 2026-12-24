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
    # One program per (b, c) output plane.  The output plane has the *padded*
    # spatial shape (Ho, Wo), because the reference pads spatially first and the
    # transpose makes LayerNorm act over the spatial axis (h, w) *per channel*.
    #
    # Reference (NCHW):
    #   padded = ZeroPad2d(x)                              # (B, C, Ho, Wo), pad == 0
    #   xT     = padded.transpose(1, -1)                   # (B, Ho, Wo, C)  [NHWC view]
    #   xTn    = LN(xT)  # affine over last axis C, normalized over (Ho, Wo)
    #   out    = xTn.transpose(1, -1)                      # (B, C, Ho, Wo)
    # Hence  out[b, c, h, w] = LN_{h,w}(padded)[b, c, h, w],  out shape (B,C,Ho,Wo).
    # Because the zero-padding slots are exactly 0 they contribute nothing to the
    # mean or variance, so the statistics reduce to the real H x W block:
    #   mean = (sum over H*W real values) / (Ho*Wo)
    #   var  = (sum over H*W (x-mean)^2) / (Ho*Wo)
    #   out[b,c,h,w] = ((x-mean)*rstd)*Wt[c] + Bs[c]   for real (h,w)
    #   out[b,c,h,w] = Bs[c]                            for padding (h,w)
    # computed per (b, c) and written directly into the output.  No transpose /
    # reshape / permute / .contiguous() and no Python-side loops are used; all
    # work is done by this single Triton kernel.
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    # ---- read the real (unpadded) H x W block, compute stats, normalize ----
    hb = tl.arange(0, SHO)
    wb = tl.arange(0, SWO)
    inmask = (hb[:, None] < H) & (wb[None, :] < W)

    xb = X + b * xsc + c * xsh
    x = tl.load(xb + hb[:, None] * xsw + wb[None, :], mask=inmask, other=0.0).to(tl.float32)

    n = Ho * Wo
    mean = tl.sum(x, 0) / n
    d = x - mean
    var = tl.sum(d * d, 0) / n
    rstd = tl.math.rsqrt(var + EPS)

    wt = tl.load(Wt + c).to(tl.float32)
    bs = tl.load(Bs + c).to(tl.float32)

    # ---- real (h, w) values: ((x - mean) * rstd) * wt + bs ----
    xn = d * rstd * wt + bs
    yb = Y + b * ysc + c * ysh
    tl.store(yb + hb[:, None] * ysw + wb[None, :], xn, mask=inmask)

    # ---- padding (h, w) values: ((0 - mean) * rstd) * wt + bs ----
    outmask = ((hb[:, None] >= H) | (wb[None, :] >= W)) & (hb[:, None] < Ho) & (wb[None, :] < Wo)
    xp = (-mean) * rstd * wt + bs
    tl.store(yb + hb[:, None] * ysw + wb[None, :], xp, mask=outmask)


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
