import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(x_ptr, w_ptr, b_ptr, out_ptr, N, C, HW, eps):
    # Fixed 256-program launch grid; the N*C row work is tiled with
    # tl.num_programs(0). Launching one program per row (grid N*C = 524288)
    # overflows Ascend's 65535 coreDim bound, so the grid is held fixed and
    # each program loops over a strided chunk of rows.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = N * C
    r0 = pid
    rstride = npg
    HWi = HW
    for r in tl.range(r0, total, rstride):
        base = r.to(tl.int64) * HWi
        offs = tl.arange(0, HWi)
        x = tl.load(x_ptr + base + offs).to(tl.float32)
        mean = tl.sum(x, 0) / HWi
        d = x - mean
        var = tl.sum(d * d, 0) / HWi
        rstd = tl.rsqrt(var + eps)
        g = r % C
        w = tl.load(w_ptr + g)
        b = tl.load(b_ptr + g)
        y = d * rstd * w + b
        tl.store(out_ptr + base + offs, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        _gn_kernel[(256,)](x, self.weight, self.bias, out, N, C, HW, self.eps)
        return out
