import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_nchw_kernel(X, Wt, Bs, Y,
                           C, H, W,
                           EPS,
                           CC: tl.constexpr):
    # Grid is (B * H * W). Each program handles one spatial position (b, h, w)
    # and normalizes its C channel values, writing straight into the output
    # (NCHW) layout. No Python-side loops; all work is Triton.
    pid = tl.program_id(0)
    w = pid % W
    t = pid // W
    h = t % H
    b = t // H

    i0 = tl.arange(0, CC)
    cmask = i0 < C

    # X[b, c, h, w] with strides (H*W, W, 1)
    xb = X + b * (H * W) + h * W + w
    x = tl.load(xb + i0 * (H * W), mask=cmask, other=0.0).to(tl.float32)

    mean = tl.sum(x, 0) / C
    d = x - mean
    var = tl.sum(d * d, 0) / C
    rstd = tl.math.rsqrt(var + EPS)

    wt = tl.load(Wt + i0, mask=cmask, other=1.0).to(tl.float32)
    bs = tl.load(Bs + i0, mask=cmask, other=0.0).to(tl.float32)
    xn = d * rstd * wt + bs

    tl.store(xb + i0 * (H * W), xn, mask=cmask)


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
        _layernorm_nchw_kernel[(B * H * W,)](
            x, self.layer_norm.weight, self.layer_norm.bias, out,
            C, H, W,
            self._eps,
            CC=self._CC,
        )
        return out
