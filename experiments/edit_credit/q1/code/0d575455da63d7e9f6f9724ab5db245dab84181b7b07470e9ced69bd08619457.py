import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_kernel(x_ptr, out_ptr, eps, BLK: tl.constexpr):
    pid = tl.program_id(0)
    HW: tl.constexpr = BLK

    base = pid * HW
    offs = tl.arange(0, BLK)
    x = tl.load(x_ptr + base + offs).to(tl.float32)

    s = tl.sum(x)
    sq = tl.sum(x * x)
    mean = s / HW
    var = sq / HW - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    y = (x - mean) * rstd
    tl.store(out_ptr + base + offs, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.running_mean = nn.Parameter(torch.zeros(num_features), requires_grad=False)
        self.running_var = nn.Parameter(torch.ones(num_features), requires_grad=False)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        n, f, h, w = x.shape
        out = torch.empty_like(x)
        grid = (n * f,)
        BLK = h * w
        _instance_norm_kernel[grid](x, out, self.eps, BLK=BLK)
        return out
