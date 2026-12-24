import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm2_kernel(
    x_ptr,
    w1_ptr, b1_ptr,
    w2_ptr, b2_ptr,
    tmp_ptr,
    out_ptr,
    C, HW, num_groups,
    eps,
    BLOCK: tl.constexpr,
):
    # grid = (N, C): each program handles one (n, c) row of length HW,
    # applying two sequential GroupNorm layers.
    n = tl.program_id(0)
    c = tl.program_id(1)

    base = x_ptr + n * C * HW
    row = base + c * HW
    count = (C // num_groups) * HW

    # ---- Layer 1: reduce group-1 stats, normalize into tmp ----
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        v = tl.load(row + idx, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(v)
        sq += tl.sum(v * v)
    mean1 = s / count
    var1 = sq / count - mean1 * mean1
    rstd1 = 1.0 / tl.sqrt(var1 + eps)

    w1 = tl.load(w1_ptr + c).to(tl.float32)
    b1 = tl.load(b1_ptr + c).to(tl.float32)
    tmp_row = tmp_ptr + n * C * HW + c * HW
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        v = tl.load(row + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean1) * rstd1 * w1 + b1
        tl.store(tmp_row + idx, y, mask=mask)

    # ---- Layer 2: reduce group-2 stats from tmp, normalize into out ----
    s2 = tl.zeros((), dtype=tl.float32)
    sq2 = tl.zeros((), dtype=tl.float32)
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        v = tl.load(tmp_row + idx, mask=mask, other=0.0).to(tl.float32)
        s2 += tl.sum(v)
        sq2 += tl.sum(v * v)
    mean2 = s2 / count
    var2 = sq2 / count - mean2 * mean2
    rstd2 = 1.0 / tl.sqrt(var2 + eps)

    w2 = tl.load(w2_ptr + c).to(tl.float32)
    b2 = tl.load(b2_ptr + c).to(tl.float32)
    out_row = out_ptr + n * C * HW + c * HW
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        v = tl.load(tmp_row + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean2) * rstd2 * w2 + b2
        tl.store(out_row + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = 1e-5
        # Match reference parameter structure (two GroupNorm layers).
        self.gn1_weight = nn.Parameter(torch.ones(num_channels))
        self.gn1_bias = nn.Parameter(torch.zeros(num_channels))
        self.gn2_weight = nn.Parameter(torch.ones(num_channels))
        self.gn2_bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        tmp = torch.empty_like(x)
        out = torch.empty_like(x)
        grid = (N, C)
        BLOCK = 2048
        _groupnorm2_kernel[grid](
            x,
            self.gn1_weight, self.gn1_bias,
            self.gn2_weight, self.gn2_bias,
            tmp, out,
            C, HW, self.num_groups,
            self.eps,
            BLOCK=BLOCK,
            num_warps=16,
        )
        return out
