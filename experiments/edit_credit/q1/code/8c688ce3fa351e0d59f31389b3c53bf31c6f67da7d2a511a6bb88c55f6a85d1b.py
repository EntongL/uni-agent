import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_mean_var_kernel(X, Mean, Var,
                        C, H, W, channels_per_group,
                        eps, BLOCK: tl.constexpr):
    # one program per (n, c)
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = X + (n * C + c) * (H * W)
    hw = H * W
    total = 0.0
    total_sq = 0.0
    for start in range(0, hw, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < hw
        x = tl.load(base + offs, mask=mask, other=0.0)
        x = tl.maximum(x, 0.0)
        total += tl.sum(x)
        total_sq += tl.sum(x * x)
    mean = total / hw
    var = total_sq / hw - mean * mean
    idx = n * C + c
    tl.store(Mean + idx, mean)
    tl.store(Var + idx, var)


@triton.jit
def _gn_norm_kernel(X, Mean, Var, Weight, Bias, Out,
                    C, H, W, channels_per_group,
                    eps, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    g = c // channels_per_group
    base = X + (n * C + c) * (H * W)
    out_base = Out + (n * C + c) * (H * W)
    hw = H * W
    mean = tl.load(Mean + (n * C + c))
    var = tl.load(Var + (n * C + c))
    inv_std = 1.0 / tl.sqrt(var + eps)
    w = tl.load(Weight + g)
    b = tl.load(Bias + g)
    for start in range(0, hw, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < hw
        x = tl.load(base + offs, mask=mask, other=0.0)
        x = tl.maximum(x, 0.0)
        y = (x - mean) * inv_std
        y = y * w + b
        tl.store(out_base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_groups, num_channels, eps, affine):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        self.channels_per_group = num_channels // num_groups
        if affine:
            self.weight = nn.Parameter(torch.ones(num_groups))
            self.bias = nn.Parameter(torch.zeros(num_groups))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        n, c, h, w = x.shape
        eps = self.eps
        cpG = self.channels_per_group
        mean = torch.empty(n * c, device=x.device, dtype=torch.float32)
        var = torch.empty(n * c, device=x.device, dtype=torch.float32)
        out = torch.empty_like(x)

        _gn_mean_var_kernel[(n, c)](
            x, mean, var, c, h, w, cpG, eps, BLOCK=1024)

        if self.affine:
            wparam = self.weight
            bparam = self.bias
        else:
            wparam = torch.ones(self.num_groups, device=x.device, dtype=x.dtype)
            bparam = torch.zeros(self.num_groups, device=x.device, dtype=x.dtype)

        _gn_norm_kernel[(n, c)](
            x, mean, var, wparam, bparam, out, c, h, w, cpG, eps, BLOCK=1024)
        return out
