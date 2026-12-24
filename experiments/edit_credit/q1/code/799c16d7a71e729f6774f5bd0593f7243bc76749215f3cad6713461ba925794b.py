import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bnlr_fused_kernel(X, W, B, OUT, alpha, eps,
                       N, C, H, W_, HW,
                       x_s0, x_s1, x_s2, x_s3,
                       o_s0, o_s1, o_s2, o_s3,
                       M: tl.constexpr, HWBLK: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.arange(0, C)
    hw = tl.arange(0, HWBLK)

    xb = X + pid * x_s0
    ob = OUT + pid * o_s0
    c2 = c[:, None]
    hw1 = hw[None, :]

    xrow = c2 * x_s1 + hw1 * x_s2
    orow = c2 * o_s1 + hw1 * o_s2
    xm = hw1 < HW
    xmask = xm

    s1 = tl.zeros((C, HWBLK), tl.float32)
    s2 = tl.zeros((C, HWBLK), tl.float32)
    for k in range(0, HW, HWBLK):
        v = tl.load(xb + xrow + k * x_s3, mask=xmask, other=0.0).to(tl.float32)
        s1 += v
        s2 += v * v
    sumv = tl.sum(s1, axis=1)
    sumq = tl.sum(s2, axis=1)
    mean = sumv / M
    var = sumq / M - mean * mean
    var = tl.maximum(var, 0.0)
    inv = tl.rsqrt(var + eps)
    w = tl.load(W + c).to(tl.float32)
    b = tl.load(B + c).to(tl.float32)
    a = w * inv
    bb = b - mean * a

    for k in range(0, HW, HWBLK):
        v = tl.load(xb + xrow + k * x_s3, mask=xmask, other=0.0).to(tl.float32)
        y = (v - mean[:, None]) * a[:, None] + bb[:, None]
        y = tl.where(y < 0.0, y * alpha, y)
        tl.store(ob + orow + k * o_s3, y, mask=xmask)


def _hw_block(hw):
    b = 128
    while b > hw:
        b //= 2
    return b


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
        N, C, H, W_ = x.shape
        Cc = int(C)
        Hc = int(H)
        Wc = int(W_)
        HW = Hc * Wc
        M = float(N) * float(HW)
        eps = self.eps
        alpha = self.alpha

        out = torch.empty((N, Cc, Hc, Wc), dtype=x.dtype, device=x.device)

        x_s0 = int(x.stride(0))
        x_s1 = int(x.stride(1))
        x_s2 = int(x.stride(2))
        x_s3 = int(x.stride(3))
        o_s0 = Cc * Hc * Wc
        o_s1 = Hc * Wc
        o_s2 = Wc
        o_s3 = 1

        HWBLK = _hw_block(HW)

        _bnlr_fused_kernel[(N,)](
            x, self.weight, self.bias, out, alpha, eps,
            N, Cc, Hc, Wc, HW,
            x_s0, x_s1, x_s2, x_s3,
            o_s0, o_s1, o_s2, o_s3,
            M=M, HWBLK=HWBLK,
        )
        return out
