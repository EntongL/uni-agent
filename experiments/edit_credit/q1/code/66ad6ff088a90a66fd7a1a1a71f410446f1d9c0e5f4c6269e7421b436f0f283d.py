import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_ln_kernel(X, Wt, Bs, Y,
                   H, W,
                   C, C2, Ho, Wo,
                   pl, pr, pt, pb,
                   EPS,
                   C2C: tl.constexpr,
                   CC: tl.constexpr):
    pid = tl.program_id(0)
    h = pid // W
    w = pid % W

    o0 = tl.arange(0, C2C)
    i0 = tl.arange(0, CC)

    i0v = i0 + pl
    x_ptr = X + h * W + w
    x_mask = (i0 >= 0) & (i0 < C) & (i0v >= 0) & (i0v < C2)
    x = tl.load(x_ptr + i0v * H * W, mask=x_mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, 0) / C
    d = x - mean
    var = tl.sum(d * d, 0) / C
    rstd = tl.math.rsqrt(var + EPS)

    wt = tl.load(Wt + i0).to(tl.float32)
    bs = tl.load(Bs + i0).to(tl.float32)
    xn = d * rstd * wt + bs

    y_ptr = Y + h * Wo + w
    y_mask = (i0v >= 0) & (i0v < C2)
    tl.store(y_ptr + i0v * Ho * Wo, xn, mask=y_mask)

    zero_mask = (o0 < pl) | (o0 >= pl + C)
    tl.store(y_ptr + o0 * Ho * Wo, tl.zeros((), tl.float32), mask=zero_mask)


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
        C2 = num_channels + padding[0] + padding[1]
        self._CC = triton.next_power_of_2(max(num_channels, 1))
        self._C2C = triton.next_power_of_2(max(C2, 1))

    def forward(self, x):
        B, C, H, W = x.shape
        pl, pr, pt, pb = self._pl, self._pr, self._pt, self._pb
        C2 = C + pl + pr
        Ho = H + pt + pb
        Wo = W + pl + pr
        out = torch.empty((B, C2, Ho, Wo), device=x.device, dtype=x.dtype)

        for b in range(B):
            xbf = x[b].contiguous()
            ybf = out[b]
            _pad_ln_kernel[(H * W,)](
                xbf, self.layer_norm.weight, self.layer_norm.bias, ybf,
                H, W, C, C2, Ho, Wo,
                pl, pr, pt, pb,
                self._eps,
                C2C=self._C2C,
                CC=self._CC,
            )
        return out
