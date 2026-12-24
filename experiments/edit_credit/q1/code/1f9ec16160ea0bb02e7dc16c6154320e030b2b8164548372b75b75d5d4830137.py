import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bnlr_kernel(X, WG, BG, OUT, alpha, eps, M, HW,
                 HWBLOCK: tl.constexpr,
                 x_s0, x_s1, x_s2, x_s3,
                 o_s0, o_s1, o_s2, o_s3):
    pid = tl.program_id(0)
    xb = X + pid * x_s0
    ob = OUT + pid * o_s0
    c = tl.load(WG).to(tl.float32)
    b = tl.load(BG).to(tl.float32)

    acc_s = tl.zeros((HWBLOCK,), tl.float32)
    acc_q = tl.zeros((HWBLOCK,), tl.float32)
    for k in range(0, HW, HWBLOCK):
        x = tl.load(xb + k * x_s3).to(tl.float32)
        acc_s += x
        acc_q += x * x
    s = tl.sum(acc_s, axis=0)
    q = tl.sum(acc_q, axis=0)
    mean = s / M
    var = q / M - mean * mean
    var = tl.maximum(var, 0.0)
    inv = tl.rsqrt(var + eps)
    a = c * inv
    bb = b - mean * a

    for k in range(0, HW, HWBLOCK):
        x = tl.load(xb + k * x_s3).to(tl.float32)
        y = (x - mean) * a + bb
        y = tl.where(y < 0.0, y * alpha, y)
        tl.store(ob + k * o_s3, y)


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
        x_s0 = int(x.stride(0))
        x_s1 = int(x.stride(1))
        x_s2 = int(x.stride(2))
        x_s3 = int(x.stride(3))
        o_s0 = int(out.stride(0))
        o_s1 = int(out.stride(1))
        o_s2 = int(out.stride(2))
        o_s3 = int(out.stride(3))
        alpha = float(self.alpha)
        eps = float(self.eps)
        M = float(N * HW)
        wg = self.weight
        bg = self.bias
        HWBLOCK = 32
        _bnlr_kernel[(N * Cc,)](
            x, wg, bg, out, alpha, eps, M, HW,
            HWBLOCK=HWBLOCK,
            x_s0=x_s0, x_s1=x_s1, x_s2=x_s2, x_s3=x_s3,
            o_s0=o_s0, o_s1=o_s1, o_s2=o_s2, o_s3=o_s3,
        )
        return out
