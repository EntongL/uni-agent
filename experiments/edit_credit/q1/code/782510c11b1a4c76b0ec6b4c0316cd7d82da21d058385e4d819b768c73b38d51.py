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

    # Pass 1: mean / var over the whole (H*W) group, tiled in HW/BLK chunks.
    s1 = 0.0
    s2 = 0.0
    for s in range(0, HW, BLK):
        v = tl.load(x_ptr + base + s + offs).to(tl.float32)
        s1 += tl.sum(v, 0)
        s2 += tl.sum(v * v, 0)
    cnt = HW.to(tl.float32)
    mean = s1 / cnt
    var = s2 / cnt - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    if AFFINE:
        w = tl.load(w_ptr + idx)
        b = tl.load(b_ptr + idx)
    else:
        w = 1.0
        b = 0.0
    scale = rstd * w

    # Pass 2: normalize + affine, tiled.
    for s in range(0, HW, BLK):
        v = tl.load(x_ptr + base + s + offs).to(tl.float32)
        y = (v - mean) * scale + b
        tl.store(out_ptr + base + s + offs, y.to(out_ptr.dtype.element_ty))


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
        BLK = 1024
        grid = (N * C,)
        _group_norm_kernel[grid](
            x, out, self.weight, self.bias,
            HW, self.eps, AFFINE=self.affine,
            BLK=BLK, num_warps=4,
        )
        return out
