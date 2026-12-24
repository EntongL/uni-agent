import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(x_ptr, mean_ptr, rstd_ptr,
                     C, H, W, eps,
                     BLK: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = (n * C + c) * (H * W)
    offs = tl.arange(0, BLK)
    acc_sum = tl.zeros((BLK,), dtype=tl.float32)
    acc_sq = tl.zeros((BLK,), dtype=tl.float32)
    for i in range(0, H * W, BLK):
        col = i + offs
        mask = col < H * W
        ptr = x_ptr + base + col
        val = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        acc_sum += val
        acc_sq += val * val
    s = tl.sum(acc_sum, 0)
    sq = tl.sum(acc_sq, 0)
    mean = s / (H * W)
    var = sq / (H * W) - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(mean_ptr + n * C + c, mean)
    tl.store(rstd_ptr + n * C + c, rstd)


@triton.jit
def _gn_apply_kernel(x_ptr, out_ptr, mean_ptr, rstd_ptr,
                     w_ptr, b_ptr,
                     C, H, W, eps,
                     BLK: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = (n * C + c) * (H * W)
    offs = tl.arange(0, BLK)
    mean = tl.load(mean_ptr + n * C + c)
    rstd = tl.load(rstd_ptr + n * C + c)
    w = tl.load(w_ptr + c)
    b = tl.load(b_ptr + c)
    for i in range(0, H * W, BLK):
        col = i + offs
        mask = col < H * W
        ptr = x_ptr + base + col
        val = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        y = (val - mean) * rstd
        y = y * w + b
        tl.store(out_ptr + base + col, y.to(x_ptr.dtype.element_ty), mask=mask)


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
        BLK = triton.next_power_of_2(H * W)
        out = torch.empty_like(x)
        mean = torch.empty((N, C), device=x.device, dtype=torch.float32)
        rstd = torch.empty((N, C), device=x.device, dtype=torch.float32)
        grid = (N, C)
        _gn_stats_kernel[grid](x, mean, rstd, C, H, W, self.eps, BLK=BLK)
        _gn_apply_kernel[grid](x, out, mean, rstd, self.weight, self.bias,
                               C, H, W, self.eps, BLK=BLK)
        return out
