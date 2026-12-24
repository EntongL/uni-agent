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
    #   rstd = 1 / sqrt(var + EPS)
    # and every output point equals the LN affine applied to the padded value:
    #   out = (padded - mean) * rstd * wt + bs,  padded = x (real) or 0 (padding).
    # All per-element arithmetic below stays rank-2; the padded spatial value is
    # selected with tl.where using an explicitly-reshaped 1D index vector so no
    # rank-0 scalar is ever broadcast into a rank-2 tensor.
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    hb = tl.arange(0, SHO)
    wb = tl.arange(0, SWO)
    hb0 = hb[:, None]
    wb0 = wb[None, :]

    # ---- padded spatial value: x inside the real H x W block, 0 on the border ----
    inmask = (hb0 < H) & (wb0 < W)
    xb = X + b * xsc + c * xsh
    x = tl.load(xb + hb0 * xsw + wb0, mask=inmask, other=0.0).to(tl.float32)
    xp = tl.where(inmask, x, 0.0)

    # ---- statistics over the real block only (padding is exactly 0) ----
    n = Ho * Wo
    mean = tl.sum(x, 0) / n
    var = tl.sum(x * x, 0) / n - mean * mean
    rstd = tl.math.rsqrt(var + EPS)

    wt = tl.load(Wt + c).to(tl.float32)
    bs = tl.load(Bs + c).to(tl.float32)

    # ---- LN affine over the padded spatial value ----
    xn = (xp - mean) * rstd * wt + bs

    yb = Y + b * ysc + c * ysh
    tl.store(yb + hb0 * ysw + wb0, xn)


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
