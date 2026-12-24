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
    pid = tl.program_id(0)
    w = pid % W
    t = pid // W
    h = t % H
    b = t // H

    i0 = tl.arange(0, CC)
    o0 = tl.arange(0, C2C)

    # read unpadded channels (x[b, c, h, w])
    i0v = i0 + pl
    xb = X + b * xsc + h * xsh + w * xsw
    xmask = (i0 >= 0) & (i0 < C) & (i0v >= 0) & (i0v < C2)
    x = tl.load(xb + i0v * xsc, mask=xmask, other=0.0).to(tl.float32)

    # LayerNorm over the num_channels (unpadded) axis
    mean = tl.sum(x, 0) / C
    d = x - mean
    var = tl.sum(d * d, 0) / C
    rstd = tl.math.rsqrt(var + EPS)

    wt = tl.load(Wt + i0).to(tl.float32)
    bs = tl.load(Bs + i0).to(tl.float32)
    xn = d * rstd * wt + bs

    # write normalized values into the (padded) output row
    yb = Y + b * ysc + h * ysh + w * ysw
    ymask = (i0v >= 0) & (i0v < C2)
    tl.store(yb + i0v * ysc, xn, mask=ymask)

    # write zeros into the channel-padding slots
    zmask = (o0 < pl) | (o0 >= pl + C)
    tl.store(yb + o0 * ysc, tl.zeros((), tl.float32), mask=zmask)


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
        out = torch.empty((B, C2, Ho, Wo), device=x.device, dtype=x.dtype)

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
