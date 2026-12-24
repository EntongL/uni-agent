import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_group_norm_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    num_groups,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    HW = H * W
    base = x_ptr + (b * C + c) * HW
    out_base = out_ptr + (b * C + c) * HW

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW

    x = tl.load(base + offs, mask=mask)
    x = tl.log(x + 1.0)

    # group mean/var over channels in same group
    g = c // (C // num_groups)
    cpg = C // num_groups
    c0 = g * cpg
    c1 = c0 + cpg

    sum_x = tl.zeros((), dtype=x.dtype)
    sum_x2 = tl.zeros((), dtype=x.dtype)
    for cc in range(c0, c1):
        xb = tl.load(x_ptr + (b * C + cc) * HW + offs, mask=mask)
        xb = tl.log(xb + 1.0)
        sum_x += tl.sum(xb)
        sum_x2 += tl.sum(xb * xb)

    total = HW * cpg
    mean = sum_x / total
    var = sum_x2 / total - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    y = (x - mean) * rstd
    tl.store(out_base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(HW)
        grid = (B * C,)
        _log1p_group_norm_kernel[grid](
            x, out, B, C, H, W,
            self.num_groups, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
