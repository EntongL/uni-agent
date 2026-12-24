import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_hardtanh_kernel(x_ptr, out_ptr, weight_ptr, bias_ptr,
                         num_spatial, eps, alpha,
                         BLOCK: tl.constexpr):
    c = tl.program_id(0)
    total = num_spatial
    base = c * total
    # pass 1: mean and var (batch stats, train mode)
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(v)
        sq += tl.sum(v * v)
    mean = s / total
    var = sq / total - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)
    # pass 2: normalize + hardtanh
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        y = tl.clamp(y, -alpha, alpha)
        tl.store(out_ptr + base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, alpha):
        super(ModelNew, self).__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum)
        self.alpha = alpha
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        num_channels = x.shape[1]
        num_spatial = x.shape[2] * x.shape[3]
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (num_channels,)
        _bn_hardtanh_kernel[grid](
            x, out,
            self.batchnorm.weight, self.batchnorm.bias,
            num_spatial, self.eps, self.alpha,
            BLOCK=BLOCK,
        )
        return out
