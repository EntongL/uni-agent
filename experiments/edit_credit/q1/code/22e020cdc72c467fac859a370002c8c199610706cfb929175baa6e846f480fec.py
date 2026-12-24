import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_reduce_kernel(
    x_ptr, mean_ptr, rstd_ptr,
    HW, eps,
    SPC: tl.constexpr,
):
    # one program per group
    g = tl.program_id(0)
    base = g.to(tl.int64) * HW
    offs = tl.arange(0, SPC)
    m1 = tl.zeros([SPC], dtype=tl.float32)
    m2 = tl.zeros([SPC], dtype=tl.float32)
    for start in range(0, HW, SPC):
        idx = start + offs
        mask = idx < HW
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        m1 += v
        m2 += v * v
    s1 = tl.sum(m1, axis=0)
    s2 = tl.sum(m2, axis=0)
    n = HW.to(tl.float32)
    mean = s1 / n
    var = s2 / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(mean_ptr + g, mean)
    tl.store(rstd_ptr + g, rstd)


@triton.jit
def _gn_apply(
    x_ptr, mean_ptr, rstd_ptr, w_ptr, b_ptr, y_ptr,
    HW, cpg,
    SPC: tl.constexpr,
):
    # one program per channel
    c = tl.program_id(0)
    g = c // cpg
    base = c.to(tl.int64) * HW
    mean = tl.load(mean_ptr + g)
    rstd = tl.load(rstd_ptr + g)
    w = tl.load(w_ptr + c).to(tl.float32)
    b = tl.load(b_ptr + c).to(tl.float32)
    offs = tl.arange(0, SPC)
    for start in range(0, HW, SPC):
        idx = start + offs
        mask = idx < HW
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        y = (v - mean) * rstd * w + b
        tl.store(y_ptr + base + idx, y.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_groups, num_channels, eps, affine):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.in_channels = in_channels
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        G = self.num_groups
        cpg = C // G
        y = torch.empty_like(x)
        mean = torch.empty(G, device=x.device, dtype=torch.float32)
        rstd = torch.empty(G, device=x.device, dtype=torch.float32)

        SPC = 1024
        _gn_reduce_kernel[(G,)](
            x, mean, rstd, HW, self.eps, SPC=SPC, num_warps=8
        )
        _gn_apply[(C,)](
            x, mean, rstd, self.weight, self.bias, y, HW, cpg,
            SPC=SPC, num_warps=8
        )
        return y
