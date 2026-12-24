import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_lrelu_kernel(
    x_ptr, w_ptr, b_ptr, running_mean_ptr, running_var_ptr, out_ptr,
    C, HW, C_HW, numel_per_ch, eps, momentum, alpha,
):
    pid = tl.program_id(0)  # channel
    offs_tile = tl.arange(0, 1024)
    total = numel_per_ch

    sum_val = 0.0
    sumsq_val = 0.0
    for start in range(0, total, 1024):
        i = start + offs_tile
        mask = i < total
        n = i // HW
        hw = i % HW
        addr = n * C_HW + pid * HW + hw
        x = tl.load(x_ptr + addr, mask=mask)
        xf = x.to(tl.float32)
        sum_val += tl.sum(xf, 0)
        sumsq_val += tl.sum(xf * xf, 0)

    M = numel_per_ch
    mean = sum_val / M
    var = sumsq_val / (M - 1) - M / (M - 1) * mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    rm = tl.load(running_mean_ptr + pid)
    rv = tl.load(running_var_ptr + pid)
    new_rm = (1.0 - momentum) * rm + momentum * mean
    new_rv = (1.0 - momentum) * rv + momentum * var
    tl.store(running_mean_ptr + pid, new_rm)
    tl.store(running_var_ptr + pid, new_rv)

    wt = tl.load(w_ptr + pid)
    bt = tl.load(b_ptr + pid)

    for start in range(0, total, 1024):
        i = start + offs_tile
        mask = i < total
        n = i // HW
        hw = i % HW
        addr = n * C_HW + pid * HW + hw
        x = tl.load(x_ptr + addr, mask=mask)
        xf = x.to(tl.float32)
        y = (xf - mean) * rstd * wt + bt
        y = tl.where(y < 0.0, y * alpha, y)
        tl.store(out_ptr + addr, y.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, eps, momentum)
        self.bn.train()
        self.eps = eps
        self.momentum = momentum
        self.alpha = alpha
        self.num_features = num_features

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        numel_per_ch = N * HW
        C_HW = C * HW
        out = torch.empty_like(x)
        w = self.bn.weight
        b = self.bn.bias
        running_mean = self.bn.running_mean
        running_var = self.bn.running_var
        grid = (C,)
        _bn2d_lrelu_kernel[grid](
            x, w, b, running_mean, running_var, out,
            C, HW, C_HW, numel_per_ch, self.eps, self.momentum, self.alpha,
        )
        return out
