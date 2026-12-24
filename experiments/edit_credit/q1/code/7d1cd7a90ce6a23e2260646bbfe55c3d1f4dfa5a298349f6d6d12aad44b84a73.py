import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, C, HW,
    num_groups, eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) pair.
    pid = tl.program_id(0)
    c = pid % C
    n = pid // C

    group = c // num_groups

    # base pointer to this (n, c) channel's HW elements
    base = x_ptr + (n * C + c) * HW

    # ---- Pass 1: compute mean and variance over the group ----
    # group covers channels [group*num_groups, (group+1)*num_groups) for this batch
    gstart = group * num_groups
    gend = (group + 1) * num_groups

    sum_val = 0.0
    sumsq_val = 0.0
    # number of elements in the group
    count = (gend - gstart) * HW

    for cc in range(gstart, gend):
        gbase = x_ptr + (n * C + cc) * HW
        for off in tl.range(0, HW, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < HW
            vals = tl.load(gbase + idx, mask=mask, other=0.0)
            vals = tl.maximum(vals, 0.0)  # relu
            sum_val += tl.sum(vals)
            sumsq_val += tl.sum(vals * vals)

    mean = sum_val / count
    var = sumsq_val / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- Pass 2: normalize and write ----
    # load weight/bias for this channel
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)

    for off in tl.range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        vals = tl.load(base + idx, mask=mask, other=0.0)
        vals = tl.maximum(vals, 0.0)  # relu
        normed = (vals - mean) * rstd * w + b
        out_ptr + (n * C + c) * HW + idx
        tl.store(out_ptr + (n * C + c) * HW + idx, normed, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_groups, num_channels, eps, affine):
        super().__init__()
        self.in_channels = in_channels
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_channels))
            self.bias = nn.Parameter(torch.zeros(num_channels))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)

        if self.affine:
            weight = self.weight
            bias = self.bias
        else:
            weight = torch.ones(C, device=x.device)
            bias = torch.zeros(C, device=x.device)

        grid = (N * C,)
        _groupnorm_kernel[grid](
            x, weight, bias, out,
            N, C, HW,
            self.num_groups, self.eps,
            BLOCK=1024,
        )
        return out
