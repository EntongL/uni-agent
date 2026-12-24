import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ln_kernel(X, Wt, Bs, Y,
                   xsc, xsh, xsw,
                   ysc, ysh, ysw,
                   H, W,
                   C, C2, Ho, Wo,
                   pl, pt, pb,
                   EPS,
                   CC: tl.constexpr,
                   C2C: tl.constexpr):
    # One program per (b, h, w) spatial position of the *unpadded* spatial grid.
    #
    # The reference computes, in NCHW:
    #   padded = ZeroPad2d(x)                 # (B, C2, Ho, Wo), padding slots == 0
    #   y[b, c, h', w'] = LN_last(padded)[b, h', w', c]
    # where LN_last normalizes over the LAST axis c of the transposed view,
    # i.e. over the C2 channel axis INCLUDING the zero-padding slots.
    #
    # We reproduce that literal value per (h', w') column:
    #   - for a real channel c = i + pl (i in [0, C)) the value is x[b, c, h, w];
    #   - for a padding channel the value is 0;
    # then we take mean/var over the whole C2 axis (padded zeros included) and
    # apply weight/bias per channel exactly as torch.nn.LayerNorm does.
    pid = tl.program_id(0)
    w = pid % W
    t = pid // W
    h = t % H
    b = t // H

    o0 = tl.arange(0, C2C)   # padded channel axis 0..C2-1
    c0 = tl.arange(0, CC)    # unpadded channel axis 0..C-1

    # ---- gather the padded column values v[c2] ----
    src = o0 - pl            # candidate real channel index
    src_ok = (src >= 0) & (src < C)
    xb = X + b * xsc + h * xsh + w * xsw
    xv = tl.load(xb + src * xsc, mask=src_ok, other=0.0).to(tl.float32)
    v = tl.where(src_ok, xv, tl.zeros((), tl.float32))   # padded slots are 0

    # ---- LayerNorm over the full C2 axis (padded zeros included) ----
    mean = tl.sum(v, 0) / C2
    dv = v - mean
    var = tl.sum(dv * dv, 0) / C2
    rstd = tl.math.rsqrt(var + EPS)

    # ---- per-channel weight/bias (identity on padding channels) ----
    wt = tl.load(Wt + c0).to(tl.float32)
    bs = tl.load(Bs + c0).to(tl.float32)
    w_full = tl.where(src_ok, wt, tl.zeros((), tl.float32))
    b_full = tl.where(src_ok, bs, tl.zeros((), tl.float32))

    yn = dv * rstd * w_full + b_full

    # ---- write the padded output row Y[b, c2, h+pt, w+pl] ----
    yb = Y + b * ysc + (h + pt) * ysh + (w + pl) * ysw
    omask = o0 < C2
    tl.store(yb + o0 * ysc, yn, mask=omask)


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
        self._CC = triton.next_power_of_2(num_channels)
        self._C2C = triton.next_power_of_2(num_channels + padding[0] + padding[1])

    def forward(self, x):
        B, C, H, W = x.shape
        pl, pr, pt, pb = self._pl, self._pr, self._pt, self._pb
        C2 = C + pl + pr
        Ho = H + pt + pb
        Wo = W + pl + pr
        out = torch.zeros((B, C2, Ho, Wo), device=x.device, dtype=x.dtype)

        xs = x.stride()
        ys = out.stride()
        _pad_ln_kernel[(B * H * W,)](
            x, self.layer_norm.weight, self.layer_norm.bias, out,
            xs[0], xs[2], xs[3],
            ys[0], ys[2], ys[3],
            H, W, C, C2, Ho, Wo,
            pl, pt, pb,
            self._eps,
            CC=self._CC,
            C2C=self._C2C,
        )
        return out
