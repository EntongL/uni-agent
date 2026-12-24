import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(x_ptr, mean_ptr, rstd_ptr,
                     C, HW, eps,
                     TB: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = (n * C + c) * HW
    offs = tl.arange(0, TB)
    cnt = tl.zeros((), dtype=tl.float32)
    msum = tl.zeros((), dtype=tl.float32)
    dsum = tl.zeros((), dtype=tl.float32)
    for s in range(0, HW, TB):
        col = s + offs
        m = col < HW
        v = tl.load(x_ptr + base + col, mask=m, other=0.0).to(tl.float32)
        cnt += tl.sum(tl.where(m, 1.0, 0.0), 0)
        msum += tl.sum(v, 0)
        dsum += tl.sum(v * v, 0)
    mean = msum / cnt
    var = dsum / cnt - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(mean_ptr + n * C + c, mean)
    tl.store(rstd_ptr + n * C + c, rstd)


@triton.jit
def _gn_apply_kernel(x_ptr, out_ptr, mean_ptr, rstd_ptr, w_ptr, b_ptr,
                     C, HW, eps,
                     TB: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = (n * C + c) * HW
    offs = tl.arange(0, TB)
    mean = tl.load(mean_ptr + n * C + c)
    rstd = tl.load(rstd_ptr + n * C + c)
    w = tl.load(w_ptr + c)
    b = tl.load(b_ptr + c)
    for s in range(0, HW, TB):
        col = s + offs
        m = col < HW
        v = tl.load(x_ptr + base + col, mask=m, other=0.0).to(tl.float32)
        y = (v - mean) * rstd
        y = y * w + b
        tl.store(out_ptr + base + col, y.to(x_ptr.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        TB = min(64, triton.next_power_of_2(HW))
        out = torch.empty_like(x)
        mean = torch.empty((N, C), device=x.device, dtype=torch.float32)
        rstd = torch.empty((N, C), device=x.device, dtype=torch.float32)
        grid = (N, C)
        _gn_stats_kernel[grid](x, mean, rstd, C, HW, self.eps, TB=TB, num_warps=1)
        _gn_apply_kernel[grid](x, out, mean, rstd, self.weight, self.bias,
                               C, HW, self.eps, TB=TB, num_warps=1)
        return out
