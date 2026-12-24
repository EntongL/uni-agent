import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bnlr_fused_kernel(X, WG, BG, OUT,
                       x_s0, x_s1, x_s2, x_s3,
                       o_s0, o_s1, o_s2, o_s3,
                       alpha, eps, M,
                       HW: tl.constexpr, HWBLOCK: tl.constexpr, CBLOCK: tl.constexpr):
    pid = tl.program_id(0)
    ch = pid % CBLOCK
    n = pid // CBLOCK
    hw = tl.arange(0, 1024)
    c = tl.arange(0, 64)
    mhw = hw < HW
    m = (mhw[:, None]) & (c[None, :] < CBLOCK)
    xo = X + n * x_s0 + c[None, :] * x_s1 + hw[:, None] * x_s2
    oo = OUT + n * o_s0 + c[None, :] * o_s1 + hw[:, None] * o_s2
    w = tl.load(WG + c).to(tl.float32)
    b = tl.load(BG + c).to(tl.float32)
    acc_s = tl.zeros((1024, 64), tl.float32)
    acc_q = tl.zeros((1024, 64), tl.float32)
    for k in tl.static_range(0, HW, HWBLOCK):
        x = tl.load(xo + k * x_s3, mask=m, other=0.0).to(tl.float32)
        acc_s += x
        acc_q += x * x
    mean = tl.sum(acc_s, 0) / M
    var = tl.sum(acc_q, 0) / M - mean * mean
    var = tl.maximum(var, 0.0)
    inv = tl.rsqrt(var + eps)
    a = w * inv
    bb = b - mean * a
    for k in tl.static_range(0, HW, HWBLOCK):
        x = tl.load(xo + k * x_s3, mask=m, other=0.0).to(tl.float32)
        y = (x - mean[None, :]) * a[None, :] + bb[None, :]
        y = tl.where(y < 0.0, y * alpha, y)
        tl.store(oo + k * o_s3, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.alpha = float(alpha)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features), persistent=True)
        self.register_buffer('running_var', torch.ones(num_features), persistent=True)
        self.register_buffer('_bn_num_batches_tracked', torch.tensor(0, dtype=torch.long), persistent=True)

    def forward(self, x):
        N = int(x.shape[0])
        Cc = int(x.shape[1])
        Hc = int(x.shape[2])
        Wc = int(x.shape[3])
        HW = Hc * Wc
        out = torch.empty_like(x)
        wg = self.weight
        bg = self.bias
        x_s0 = int(x.stride(0))
        x_s1 = int(x.stride(1))
        x_s2 = int(x.stride(2))
        x_s3 = int(x.stride(3))
        o_s0 = int(out.stride(0))
        o_s1 = int(out.stride(1))
        o_s2 = int(out.stride(2))
        o_s3 = int(out.stride(3))
        _bnlr_fused_kernel[(N * Cc,)](
            x, wg, bg, out,
            x_s0, x_s1, x_s2, x_s3,
            o_s0, o_s1, o_s2, o_s3,
            self.alpha, self.eps, float(N * HW),
            HW=HW, HWBLOCK=1024, CBLOCK=Cc,
        )
        return out
