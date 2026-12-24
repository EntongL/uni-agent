import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_hardtanh_kernel(x_ptr, out_ptr, weight_ptr, bias_ptr,
                         N, HW, C, eps,
                         BLOCK: tl.constexpr, ALPHA: tl.constexpr):
    c = tl.program_id(0)
    # BatchNorm2d normalizes over N and HW for each channel c.
    # NCHW layout: index = n*C + c + hw
    total = N * HW
    # pass 1: mean and var over all (n, hw) for this channel
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        # decompose flat (n*HW + hw) index into n and hw
        n = idx // HW
        hw = idx % HW
        addr = n * C + c + hw
        v = tl.load(x_ptr + addr, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(v)
        sq += tl.sum(v * v)
    mean = s / total
    var = sq / total - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)
    # pass 2
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        n = idx // HW
        hw = idx % HW
        addr = n * C + c + hw
        v = tl.load(x_ptr + addr, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        y = tl.where(y > ALPHA, ALPHA, y)
        y = tl.where(y < -ALPHA, -ALPHA, y)
        tl.store(out_ptr + addr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, alpha):
        super(ModelNew, self).__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum)
        self.alpha = alpha
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (C,)
        _bn_hardtanh_kernel[grid](
            x, out,
            self.batchnorm.weight, self.batchnorm.bias,
            N, HW, C, self.eps,
            BLOCK=BLOCK, ALPHA=self.alpha,
        )
        return out
