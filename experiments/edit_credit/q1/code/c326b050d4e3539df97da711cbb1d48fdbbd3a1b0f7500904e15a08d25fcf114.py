import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_mean_var_kernel(x_ptr, mean_ptr, rstd_ptr, B, C, HW, eps, BLOCK_SIZE: tl.constexpr):
    n = tl.program_id(0)
    b = n // C
    c = n - b * C
    base = x_ptr + (b * C + c) * HW
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, 0) / HW
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, 0) / HW
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(mean_ptr + n, mean)
    tl.store(rstd_ptr + n, rstd)


@triton.jit
def _gn_apply_kernel(x_ptr, w_ptr, b_ptr, mean_ptr, rstd_ptr, out_ptr, B, C, HW,
                     HAS_AFFINE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    n = tl.program_id(0)
    b = n // C
    c = n - b * C
    base = x_ptr + (b * C + c) * HW
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + n)
    rstd = tl.load(rstd_ptr + n)
    if HAS_AFFINE:
        w = tl.load(w_ptr + c)
        bias = tl.load(b_ptr + c)
    else:
        w = 1.0
        bias = 0.0
    y = (x - mean) * rstd * w + bias
    tl.store(out_ptr + (b * C + c) * HW + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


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
        out = torch.empty_like(x)
        mean = torch.empty(N, dtype=torch.float32, device=x.device)
        rstd = torch.empty(N, dtype=torch.float32, device=x.device)
        _gn_mean_var_kernel[(N,)](x, mean, rstd, B, C, HW, self.eps, BLOCK_SIZE=triton.next_power_of_2(HW))
        if self.affine:
            w = self.weight
            b = self.bias
        else:
            w = x.new_zeros(C)
            b = x.new_zeros(C)
        _gn_apply_kernel[(N,)](x, w, b, mean, rstd, out, B, C, HW,
                               HAS_AFFINE=self.affine, BLOCK_SIZE=triton.next_power_of_2(HW))
        return out
