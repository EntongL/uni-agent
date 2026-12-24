import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(x_ptr, out_ptr, w_ptr, b_ptr,
                       HW, eps, AFFINE: tl.constexpr, BLK: tl.constexpr):
    idx = tl.program_id(0)
    base = idx * HW
    offs = tl.arange(0, BLK)
    m = offs < HW
    xb = x_ptr + base + offs
    v = tl.load(xb, mask=m, other=0.0).to(tl.float32)
    cnt = tl.sum(tl.where(m, 1.0, 0.0), 0)
    mean = tl.sum(v, 0) / cnt
    d = tl.where(m, v - mean, 0.0)
    var = tl.sum(d * d, 0) / cnt
    rstd = 1.0 / tl.sqrt(var + eps)
    if AFFINE:
        w = tl.load(w_ptr + idx)
        b = tl.load(b_ptr + idx)
    else:
        w = 1.0
        b = 0.0
    y = (v - mean) * (rstd * w) + b
    tl.store(out_ptr + base + offs, y.to(out_ptr.dtype.element_ty), mask=m)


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
        out = torch.empty_like(x)
        BLK = triton.next_power_of_2(HW)
        grid = (N * C,)
        _group_norm_kernel[grid](
            x, out, self.weight, self.bias,
            HW, self.eps, AFFINE=self.affine,
            BLK=BLK, num_warps=4,
        )
        return out
