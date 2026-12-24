import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gnr_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    C, H, W, channels_per_group, eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    HW = H * W
    base = (b * C + c) * HW

    offs = tl.arange(0, BLOCK_SIZE)

    # ---- Pass 1: mean and variance over the channel's HW elements ----
    sum_x = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    sum_x2 = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for start in tl.range(0, HW, BLOCK_SIZE):
        cur = start + offs
        m = cur < HW
        v = tl.load(x_ptr + base + cur, mask=m, other=0.0)
        sum_x += v
        sum_x2 += v * v
    n = HW
    mean = tl.sum(sum_x) / n
    var = tl.sum(sum_x2) / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # group affine params (indexed by channel)
    w = tl.load(weight_ptr + c)
    bpar = tl.load(bias_ptr + c)

    # ---- Pass 2: normalize, apply affine, remainder by 2.0 ----
    for start in tl.range(0, HW, BLOCK_SIZE):
        cur = start + offs
        m = cur < HW
        v = tl.load(x_ptr + base + cur, mask=m, other=0.0)
        y = (v - mean) * rstd * w + bpar
        # torch.remainder(y, 2.0) = y - 2.0 * floor(y / 2.0)
        y = y - 2.0 * tl.floor(y / 2.0)
        tl.store(out_ptr + base + cur, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = 1e-5

    def forward(self, x):
        b, C, H, W = x.shape
        out = torch.empty_like(x)
        x = x.contiguous()
        HW = H * W
        BLOCK_SIZE = triton.next_power_of_2(HW)
        if BLOCK_SIZE > 1024:
            BLOCK_SIZE = 1024
        grid = (b * C,)
        _gnr_kernel[grid](
            x, self.weight, self.bias, out,
            C, H, W, C // self.num_groups, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
