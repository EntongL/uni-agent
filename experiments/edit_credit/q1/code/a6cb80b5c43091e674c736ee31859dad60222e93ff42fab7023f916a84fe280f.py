import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_group_norm_fused(X, OUT,
                            C, HW, NG, cpg, eps, group_size,
                            HW_BLOCK: tl.constexpr, CPG: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // NG
    g = pid % NG
    c0 = g * CPG

    cb = tl.arange(0, CPG)
    hb = tl.arange(0, HW_BLOCK)
    offs = (n * C + c0 + cb[:, None]) * HW + hb[None, :]

    tile = tl.load(X + offs)
    lv = tl.log(tile + 1.0)

    s_val = tl.sum(lv)
    sq_val = tl.sum(lv * lv)
    mean = s_val / group_size
    var = sq_val / group_size - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    normed = (lv - mean) * rstd
    tl.store(OUT + offs, normed)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        cpg = C // self.num_groups
        NG = self.num_groups
        out = torch.empty_like(x)
        group_size = cpg * HW

        grid = (N * NG,)
        _log1p_group_norm_fused[grid](
            x, out,
            C, HW, NG, cpg, self.eps, group_size,
            HW_BLOCK=HW, CPG=cpg,
        )
        return out
