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
    s1 = tl.zeros((), dtype=tl.float32)
    s2 = tl.zeros((), dtype=tl.float32)
    for start in tl.range(0, HW, BLOCK_SIZE):
        idx = start + offs
        mask = idx < HW
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        s1 += tl.sum(x, 0)
        s2 += tl.sum(x * x, 0)
    mean = s1 / HW
    var = s2 / HW - mean * mean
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
    mean = tl.load(mean_ptr + n)
    rstd = tl.load(rstd_ptr + n)
    if HAS_AFFINE:
        w = tl.load(w_ptr + c)
        bias = tl.load(b_ptr + c)
    else:
        w = 1.0
        bias = 0.0
    for start in tl.range(0, HW, BLOCK_SIZE):
        idx = start + offs
        mask = idx < HW
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd * w + bias
        tl.store(out_ptr + (b * C + c) * HW + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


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
        BLOCK = 1024
        _gn_mean_var_kernel[(N,)](x, mean, rstd, B, C, HW, self.eps, BLOCK_SIZE=BLOCK)
        if self.affine:
            w = self.weight
            b = self.bias
        else:
            w = x.new_zeros(1)
            b = x.new_zeros(1)
        _gn_apply_kernel[(N,)](x, w, b, mean, rstd, out, B, C, HW,
                               HAS_AFFINE=self.affine, BLOCK_SIZE=BLOCK)
        return out
