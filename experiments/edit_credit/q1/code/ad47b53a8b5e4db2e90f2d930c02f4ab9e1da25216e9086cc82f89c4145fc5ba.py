import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_normalize_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    C, HW, N,
    BLOCK_HW: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)

    # Each program handles one (n, c) channel.
    # Sum over HW elements to compute mean and variance.
    base = (n * C + c) * HW
    total = 0.0
    total_sq = 0.0
    for off in tl.range(0, HW, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < HW
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)

    mean = total / HW
    var = total_sq / HW - mean * mean
    rstd = tl.rsqrt(var + 1e-5)

    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)

    for off in tl.range(0, HW, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < HW
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        normed = (vals - mean) * rstd * w + b
        tl.store(out_ptr + base + idx, normed, mask=mask)


@triton.jit
def _cat_kernel(
    x1_ptr, x2_ptr, out_ptr,
    C1, C2, HW, N,
    BLOCK_HW: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    if c < C1:
        base_in = (n * C1 + c) * HW
        base_out = (n * (C1 + C2) + c) * HW
    else:
        c2 = c - C1
        base_in = (n * C2 + c2) * HW
        base_out = (n * (C1 + C2) + c) * HW

    for off in tl.range(0, HW, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < HW
        vals = tl.load(x1_ptr + base_in + idx, mask=mask, other=0.0)
        tl.store(out_ptr + base_out + idx, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.register_buffer('weight1', torch.ones(num_features1))
        self.register_buffer('bias1', torch.zeros(num_features1))
        self.register_buffer('weight2', torch.ones(num_features2))
        self.register_buffer('bias2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        out = torch.empty((N, C1 + C2, H, W), dtype=x1.dtype, device=x1.device)

        x1_norm = torch.empty_like(x1)
        x2_norm = torch.empty_like(x2)

        BLOCK_HW = 1024
        grid1 = (N, C1)
        _bn_normalize_kernel[grid1](
            x1, x1_norm, self.weight1, self.bias1,
            C1, HW, N, BLOCK_HW=BLOCK_HW,
        )
        grid2 = (N, C2)
        _bn_normalize_kernel[grid2](
            x2, x2_norm, self.weight2, self.bias2,
            C2, HW, N, BLOCK_HW=BLOCK_HW,
        )

        grid3 = (N, C1 + C2)
        _cat_kernel[grid3](
            x1_norm, x2_norm, out,
            C1, C2, HW, N, BLOCK_HW=BLOCK_HW,
        )
        return out
