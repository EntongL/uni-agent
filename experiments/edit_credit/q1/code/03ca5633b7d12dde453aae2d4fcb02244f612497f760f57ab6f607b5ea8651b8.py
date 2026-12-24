import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_mean_var_kernel(x_ptr, mean_ptr, rstd_ptr, HWD, eps, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * HWD
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HWD
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, 0) / HWD
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, 0) / HWD
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(mean_ptr + pid, mean)
    tl.store(rstd_ptr + pid, rstd)


@triton.jit
def _gn_apply_kernel(x_ptr, w_ptr, b_ptr, mean_ptr, rstd_ptr, out_ptr, HWD,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * HWD
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HWD
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + pid)
    rstd = tl.load(rstd_ptr + pid)
    w = tl.load(w_ptr + pid)
    b = tl.load(b_ptr + pid)
    y = (x - mean) * rstd * w + b
    tl.store(out_ptr + pid * HWD + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.register_buffer('weight', torch.ones(num_features))
        self.register_buffer('bias', torch.zeros(num_features))

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        N = B * C
        HWD = C * HW
        x2d = x.view(N, HWD)
        out = torch.empty_like(x2d)
        mean = torch.empty(N, dtype=torch.float32, device=x.device)
        rstd = torch.empty(N, dtype=torch.float32, device=x.device)
        _gn_mean_var_kernel[(N,)](x2d, mean, rstd, HWD, self.eps, BLOCK_SIZE=triton.next_power_of_2(HWD))
        if self.affine:
            w = self.weight.view(C)
            b = self.bias.view(C)
        else:
            w = x2d.new_ones(C)
            b = x2d.new_zeros(C)
        _gn_apply_kernel[(N,)](x2d, w, b, mean, rstd, out, HWD, BLOCK_SIZE=triton.next_power_of_2(HWD))
        return out.view(B, C, H, W)
