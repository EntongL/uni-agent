import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_channel_kernel(X, Wt, Bs, Y,
                       C, HW,
                       EPS,
                       CC: tl.constexpr):
    # one program per (b,h,w) spatial position; normalizes over the C channel axis
    pid = tl.program_id(0)
    i0 = tl.arange(0, CC)
    cmask = i0 < C
    base = X + pid * C
    x = tl.load(base + i0, mask=cmask, other=0.0).to(tl.float32)

    mean = tl.sum(x, 0) / C
    d = x - mean
    var = tl.sum(d * d, 0) / C
    rstd = tl.math.rsqrt(var + EPS)

    wt = tl.load(Wt + i0, mask=cmask, other=1.0).to(tl.float32)
    bs = tl.load(Bs + i0, mask=cmask, other=0.0).to(tl.float32)
    xn = d * rstd * wt + bs

    yb = Y + pid * C
    tl.store(yb + i0, xn, mask=cmask)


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

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        xflat = x.reshape(B * C, H * W).t().contiguous()  # (B*H*W, C)
        yflat = out.reshape(B * C, H * W).t()
        _ln_channel_kernel[(B * H * W,)](
            xflat, self.layer_norm.weight, self.layer_norm.bias, yflat,
            C, H * W,
            self._eps,
            CC=self._CC,
        )
        return out
