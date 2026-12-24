import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_leaky_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                     N, C, HW, NCHW, total, eps, alpha,
                     BLOCK: tl.constexpr):
    c = tl.program_id(0)
    base = c * HW
    # ---- pass 1: per-channel mean and biased var over (n, hw) ----
    s = tl.zeros((), dtype=tl.float32)
    ss = tl.zeros((), dtype=tl.float32)
    for n in range(N):
        rowbase = x_ptr + n * NCHW + base
        for hw0 in tl.range(0, HW, BLOCK):
            offs = hw0 + tl.arange(0, BLOCK)
            m = offs < HW
            v = tl.load(rowbase + offs, mask=m, other=0.0).to(tl.float32)
            s += tl.sum(v)
            ss += tl.sum(v * v)
    mean = s / total
    var = ss / total - mean * mean
    invstd = 1.0 / tl.sqrt(var + eps)
    wc = tl.load(w_ptr + c)
    bc = tl.load(b_ptr + c)
    # ---- pass 2: normalize + LeakyReLU ----
    for n in range(N):
        rowbase_in = x_ptr + n * NCHW + base
        rowbase_out = out_ptr + n * NCHW + base
        for hw0 in tl.range(0, HW, BLOCK):
            offs = hw0 + tl.arange(0, BLOCK)
            m = offs < HW
            v = tl.load(rowbase_in + offs, mask=m, other=0.0).to(tl.float32)
            y = (v - mean) * invstd * wc + bc
            y = tl.where(y > 0.0, y, alpha * y)
            tl.store(rowbase_out + offs, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum)
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)
        self.eps = eps
        self.momentum = momentum
        self.alpha = alpha

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        NCHW = C * HW
        total = N * HW
        x32 = x.contiguous().float()
        out = torch.empty_like(x32)
        w = self.batchnorm.weight
        b = self.batchnorm.bias
        _bn_leaky_kernel[(C,)](x32, w, b, out, N, C, HW, NCHW, total,
                               self.eps, self.alpha, BLOCK=1024)
        return out
