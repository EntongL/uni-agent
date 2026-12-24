import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm2d_kernel(
    x_ptr, mean_ptr, var_ptr, weight_ptr, bias_ptr, out_ptr,
    C, HW, N, eps, BLOCK: tl.constexpr,
):
    # grid: (C, N). Each program normalizes one (channel, batch) plane.
    c = tl.program_id(0)
    n = tl.program_id(1)
    mean = tl.load(mean_ptr + c)
    var = tl.load(var_ptr + c)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    inv_std = tl.rsqrt(var + eps)
    base = x_ptr + (n * C + c) * HW
    out_base = out_ptr + (n * C + c) * HW
    off = tl.arange(0, BLOCK)
    for start in range(0, HW, BLOCK):
        idx = start + off
        mask = idx < HW
        v = tl.load(base + idx, mask=mask, other=0.0)
        y = (v - mean) * inv_std * w + b
        tl.store(out_base + idx, y, mask=mask)


@triton.jit
def _batchnorm2d_kernel_x2(
    x1_ptr, x2_ptr,
    mean1_ptr, var1_ptr, weight1_ptr, bias1_ptr,
    mean2_ptr, var2_ptr, weight2_ptr, bias2_ptr,
    out_ptr,
    C1, C2, HW, N, eps, BLOCK: tl.constexpr,
):
    # grid: (C1 + C2, N). Programs with c < C1 normalize x1, else x2.
    c = tl.program_id(0)
    n = tl.program_id(1)
    off = tl.arange(0, BLOCK)
    if c < C1:
        mean = tl.load(mean1_ptr + c)
        var = tl.load(var1_ptr + c)
        w = tl.load(weight1_ptr + c)
        b = tl.load(bias1_ptr + c)
        base = x1_ptr + (n * C1 + c) * HW
        out_base = out_ptr + (n * C1 + c) * HW
    else:
        c2 = c - C1
        mean = tl.load(mean2_ptr + c2)
        var = tl.load(var2_ptr + c2)
        w = tl.load(weight2_ptr + c2)
        b = tl.load(bias2_ptr + c2)
        base = x2_ptr + (n * C2 + c2) * HW
        out_base = out_ptr + (n * (C1 + C2) + c) * HW
    inv_std = tl.rsqrt(var + eps)
    for start in range(0, HW, BLOCK):
        idx = start + off
        mask = idx < HW
        v = tl.load(base + idx, mask=mask, other=0.0)
        y = (v - mean) * inv_std * w + b
        tl.store(out_base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.eps = 1e-5
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        N, C1, H, W = x1.shape
        C2 = self.num_features2
        HW = H * W
        out = torch.empty((N, C1 + C2, H, W), dtype=x1.dtype, device=x1.device)
        grid = (C1 + C2, N)
        _batchnorm2d_kernel_x2[grid](
            x1, x2,
            self.bn1.running_mean, self.bn1.running_var,
            self.bn1.weight, self.bn1.bias,
            self.bn2.running_mean, self.bn2.running_var,
            self.bn2.weight, self.bn2.bias,
            out,
            C1, C2, HW, N, self.eps,
            BLOCK=1024,
        )
        return out
