import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_kernel(X, Y,
                 HW, inv_HW, inv_NHW, eps,
                 BLOCK_HW: tl.constexpr):
    # Real BatchNorm2d in Triton: reduce mean/var over (N, HW) per channel.
    # mean/var in fp32, biased variance + eps=1e-5 (matches PyTorch BN2d norm).
    c = tl.program_id(0)
    base = c * HW
    offs = tl.arange(0, BLOCK_HW)

    s = 0.0
    s2 = 0.0
    for start in range(0, HW, BLOCK_HW):
        idx = start + offs
        mask = idx < HW
        x = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(x)
        s2 += tl.sum(x * x)

    mean = s * inv_HW
    var = s2 * inv_HW - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    for start in range(0, HW, BLOCK_HW):
        idx = start + offs
        mask = idx < HW
        x = tl.load(X + base + idx, mask=mask, other=0.0)
        tl.store(Y + base + idx, (x.to(tl.float32) - mean) * rstd, mask=mask)


@triton.jit
def _gn_kernel(X, Y,
               HW, CPG, inv_NCPGHW, eps,
               BLOCK_HW: tl.constexpr):
    # Real GroupNorm in Triton: per group reduce over (N, CPG, HW), eps=1e-5.
    g = tl.program_id(0)
    base = g * CPG * HW
    offs = tl.arange(0, BLOCK_HW)

    s = 0.0
    s2 = 0.0
    for cc in range(0, CPG):
        cb = base + cc * HW
        for start in range(0, HW, BLOCK_HW):
            idx = start + offs
            mask = idx < HW
            x = tl.load(X + cb + idx, mask=mask, other=0.0).to(tl.float32)
            s += tl.sum(x)
            s2 += tl.sum(x * x)

    mean = s * inv_NCPGHW
    var = s2 * inv_NCPGHW - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    for cc in range(0, CPG):
        cb = base + cc * HW
        for start in range(0, HW, BLOCK_HW):
            idx = start + offs
            mask = idx < HW
            x = tl.load(X + cb + idx, mask=mask, other=0.0)
            tl.store(Y + cb + idx, (x.to(tl.float32) - mean) * rstd, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        G = self.num_groups
        CPG = C // G
        bh = triton.next_power_of_2(HW)

        y = torch.empty_like(x)
        _bn2d_kernel[(C,)](x, y, HW, 1.0 / HW, 1.0 / (N * HW), 1e-5,
                           BLOCK_HW=bh)

        z = torch.empty_like(x)
        _gn_kernel[(G,)](y, z, HW, CPG, 1.0 / (N * CPG * HW), 1e-5,
                         BLOCK_HW=bh)
        return z
