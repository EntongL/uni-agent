import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fused_kernel(x_ptr, out_ptr, w_ptr, b_ptr,
                     C, HW, eps,
                     BLK: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = (n * C + c) * HW
    offs = tl.arange(0, BLK)
    mask = offs < HW
    ptr = x_ptr + base + offs
    val = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
    cnt = tl.sum(tl.where(mask, 1.0, 0.0), 0)
    mean = tl.sum(val, 0) / cnt
    d = val - mean
    var = tl.sum(d * d, 0) / cnt
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + c)
    b = tl.load(b_ptr + c)
    y = (d * rstd) * w + b
    tl.store(out_ptr + base + offs, y.to(x_ptr.dtype.element_ty), mask=mask)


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
        BLK = triton.next_power_of_2(HW)
        out = torch.empty_like(x)
        grid = (N, C)
        _gn_fused_kernel[grid](x, out, self.weight, self.bias,
                               C, HW, self.eps, BLK=BLK, num_warps=1)
        return out
