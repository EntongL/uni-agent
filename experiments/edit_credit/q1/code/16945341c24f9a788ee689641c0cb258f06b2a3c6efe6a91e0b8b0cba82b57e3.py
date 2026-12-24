import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(x_ptr, mean_ptr, var_ptr,
                     N, C, HW, NCHW, total,
                     BLOCK: tl.constexpr):
    c = tl.program_id(0)
    base = c * HW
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
    # biased var: E[(x-mean)^2] = E[x^2] - mean^2
    var = ss / total - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _bn_apply_kernel(x_ptr, mean_ptr, var_ptr, w_ptr, b_ptr, out_ptr,
                     N, C, HW, NCHW, eps, alpha,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    c = pid
    hw0 = 0
    # Each program handles one channel c across all n.
    # Grid = C. Loop over n and hw tiles.
    invstd_ptr = var_ptr
    mean_c = tl.load(mean_ptr + c)
    var_c = tl.load(var_ptr + c)
    invstd = 1.0 / tl.sqrt(var_c + eps)
    wc = tl.load(w_ptr + c)
    bc = tl.load(b_ptr + c)
    base = c * HW
    for n in range(N):
        rowbase_in = x_ptr + n * NCHW + base
        rowbase_out = out_ptr + n * NCHW + base
        for hw0 in tl.range(0, HW, BLOCK):
            offs = hw0 + tl.arange(0, BLOCK)
            m = offs < HW
            v = tl.load(rowbase_in + offs, mask=m, other=0.0).to(tl.float32)
            y = (v - mean_c) * invstd * wc + bc
            # LeakyReLU: y if y>0 else alpha*y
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
        mean = torch.empty(C, device=x.device, dtype=torch.float32)
        var = torch.empty(C, device=x.device, dtype=torch.float32)
        _bn_stats_kernel[(C,)](x32, mean, var, N, C, HW, NCHW, total, BLOCK=1024)
        w = self.batchnorm.weight
        b = self.batchnorm.bias
        _bn_apply_kernel[(C,)](x32, mean, var, w, b, out, N, C, HW, NCHW,
                               self.eps, self.alpha, BLOCK=1024)
        # Update running buffers to mirror nn.BatchNorm2d training semantics.
        if self.training:
            M = float(total)
            unbiased_var = var * (M / (M - 1.0))
            self.batchnorm.running_var.copy_((1 - self.momentum) * self.batchnorm.running_var + self.momentum * unbiased_var)
            self.batchnorm.running_mean.copy_((1 - self.momentum) * self.batchnorm.running_mean + self.momentum * mean)
        return out
