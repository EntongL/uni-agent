import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_eval_kernel(X, Out,
                      N, C, HW,
                      BLOCK_HW: tl.constexpr):
    # eval-mode BatchNorm2d: reduce mean/var over (N, HW) for each channel c.
    # Each program handles one channel.
    c = tl.program_id(0)
    base = c * HW
    offs = tl.arange(0, BLOCK_HW)
    mean = 0.0
    m2 = 0.0
    for start in range(0, HW, BLOCK_HW):
        idx = start + offs
        mask = idx < HW
        x = tl.load(X + base + idx, mask=mask, other=0.0)
        mean += tl.sum(x)
        m2 += tl.sum(x * x)
    mean = mean / HW
    var = m2 / HW - mean * mean
    var = tl.maximum(var, 1e-5)
    rstd = 1.0 / tl.sqrt(var)
    for start in range(0, HW, BLOCK_HW):
        idx = start + offs
        mask = idx < HW
        x = tl.load(X + base + idx, mask=mask, other=0.0)
        y = (x - mean) * rstd
        tl.store(Out + base + idx, y, mask=mask)


@triton.jit
def _gn_eval_kernel(X, Out,
                    N, C, HW, G,
                    CPG, HW_PER_GROUP,
                      BLOCK_HW: tl.constexpr):
    # eval-mode GroupNorm: reduce mean/var over (N, CPG, HW) for each group g.
    # Each program handles one group.
    g = tl.program_id(0)
    c0 = g * CPG
    base = c0 * HW
    offs = tl.arange(0, BLOCK_HW)
    mean = 0.0
    m2 = 0.0
    for cc in range(0, CPG):
        cb = base + cc * HW
        for start in range(0, HW, BLOCK_HW):
            idx = start + offs
            mask = idx < HW
            x = tl.load(X + cb + idx, mask=mask, other=0.0)
            mean += tl.sum(x)
            m2 += tl.sum(x * x)
    cnt = N * CPG * HW
    mean = mean / cnt
    var = m2 / cnt - mean * mean
    var = tl.maximum(var, 1e-5)
    rstd = 1.0 / tl.sqrt(var)
    for cc in range(0, CPG):
        cb = base + cc * HW
        for start in range(0, HW, BLOCK_HW):
            idx = start + offs
            mask = idx < HW
            x = tl.load(X + cb + idx, mask=mask, other=0.0)
            y = (x - mean) * rstd
            tl.store(Out + cb + idx, y, mask=mask)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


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
        HW_PER_GROUP = CPG * HW

        # Stage 1: eval-mode BatchNorm2d.
        buf1 = torch.empty_like(x)
        _bn2d_eval_kernel[(C,)](x, buf1, N, C, HW, BLOCK_HW=_next_pow2(HW))

        # Stage 2: eval-mode GroupNorm.
        buf2 = torch.empty_like(buf1)
        _gn_eval_kernel[(G,)](buf1, buf2, N, C, HW, G, CPG, HW_PER_GROUP,
                              BLOCK_HW=_next_pow2(HW))
        return buf2
