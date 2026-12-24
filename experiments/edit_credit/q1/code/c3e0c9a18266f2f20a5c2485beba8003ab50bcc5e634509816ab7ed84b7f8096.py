import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(
    x_ptr, y_ptr,
    w_ptr, b_ptr,
    HW, cpg, eps,
    AFFINE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Single fused kernel: one program per group.
    # Phase 1: reduce the whole group (cpg channels x HW) to sum / sumsq.
    # Phase 2: re-walk the group, normalizing each element with the group
    #          mean/rstd and the per-channel affine params.
    g = tl.program_id(0)
    base = g.to(tl.int64) * cpg * HW
    offs = tl.arange(0, BLOCK)

    s1 = tl.zeros([BLOCK], dtype=tl.float32)
    s2 = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, cpg * HW, BLOCK):
        idx = start + offs
        mask = idx < cpg * HW
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        s1 += v
        s2 += v * v
    n = (cpg * HW).to(tl.float32)
    mean = tl.sum(s1, axis=0) / n
    var = tl.sum(s2, axis=0) / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    for c in range(cpg):
        if AFFINE:
            w = tl.load(w_ptr + g * cpg + c).to(tl.float32)
            b = tl.load(b_ptr + g * cpg + c).to(tl.float32)
        else:
            w = 1.0
            b = 0.0
        cbase = base + c.to(tl.int64) * HW
        for start in range(0, HW, BLOCK):
            idx = start + offs
            mask = idx < HW
            v = tl.load(x_ptr + cbase + idx, mask=mask, other=0.0).to(tl.float32)
            v = tl.maximum(v, 0.0)
            y = (v - mean) * rstd * w + b
            tl.store(y_ptr + cbase + idx, y.to(x_ptr.dtype.element_ty), mask=mask)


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

        BLOCK = 1024
        _gn_kernel[(G,)](
            x, y, self.weight, self.bias,
            HW, cpg, self.eps,
            AFFINE=self.affine,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return y
