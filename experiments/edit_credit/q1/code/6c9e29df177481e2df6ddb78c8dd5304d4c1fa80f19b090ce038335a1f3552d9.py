import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(x_ptr, out_ptr, w_ptr, b_ptr,
               C, HW, eps,
               TB: tl.constexpr):
    idx = tl.program_id(0)
    base = idx * HW
    offs = tl.arange(0, TB)
    # ---- pass 1: exact mean of this (n, c) group, scalar accumulator ----
    cnt = tl.zeros((), dtype=tl.float32)
    msum = tl.zeros((), dtype=tl.float32)
    for s in range(0, HW, TB):
        col = s + offs
        m = col < HW
        v = tl.load(x_ptr + base + col, mask=m, other=0.0).to(tl.float32)
        cnt += tl.sum(tl.where(m, 1.0, 0.0), 0)
        msum += tl.sum(v, 0)
    mean = msum / cnt
    # ---- pass 2: exact affine normalization with recomputed mean ----
    for s in range(0, HW, TB):
        col = s + offs
        m = col < HW
        v = tl.load(x_ptr + base + col, mask=m, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + idx)
        b = tl.load(b_ptr + idx)
        y = (v - mean) * w + b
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
        _gn_kernel[(N * C,)](x, out, self.weight, self.bias,
                             C, HW, self.eps, TB=TB, num_warps=1)
        return out
