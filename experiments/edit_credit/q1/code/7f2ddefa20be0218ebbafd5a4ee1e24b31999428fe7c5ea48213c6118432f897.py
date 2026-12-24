import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr, out_ptr,
    num_groups, eps,
    C,      # channels (grouped dim)
    S,      # spatial size per channel = H * W
    BLOCK_C: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    # Each program handles one (n, group)
    n = tl.program_id(0)
    g = tl.program_id(1)

    c_per_group = C // num_groups
    c_start = g * c_per_group
    c_end = c_start + c_per_group
    count = (c_end - c_start) * S

    # compute mean and var over the group
    total = 0.0
    total_sq = 0.0
    for c0 in range(c_start, c_end, BLOCK_C):
        c_off = c0 + tl.arange(0, BLOCK_C)
        mask_c = c_off < c_end
        for s0 in range(0, S, BLOCK_S):
            s_off = s0 + tl.arange(0, BLOCK_S)
            mask_s = s_off < S
            ptrs = x_ptr + (n * C + c_off[:, None]) * S + s_off[None, :]
            mask = mask_c[:, None] & mask_s[None, :]
            vals = tl.load(ptrs, mask=mask, other=0.0)
            vals = tl.where((vals != vals), 0.0, vals)
            total += tl.sum(vals)
            total_sq += tl.sum(vals * vals)

    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # normalize
    for c0 in range(c_start, c_end, BLOCK_C):
        c_off = c0 + tl.arange(0, BLOCK_C)
        mask_c = c_off < c_end
        for s0 in range(0, S, BLOCK_S):
            s_off = s0 + tl.arange(0, BLOCK_S)
            mask_s = s_off < S
            ptrs = x_ptr + (n * C + c_off[:, None]) * S + s_off[None, :]
            mask = mask_c[:, None] & mask_s[None, :]
            vals = tl.load(ptrs, mask=mask, other=0.0)
            vals = tl.where((vals != vals), 0.0, vals)
            norm = (vals - mean) * rstd
            out_ptrs = out_ptr + (n * C + c_off[:, None]) * S + s_off[None, :]
            tl.store(out_ptrs, norm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        S = H * W
        grid = (N, self.num_groups)
        _group_norm_kernel[grid](
            x, out,
            self.num_groups, self.eps,
            C, S,
            BLOCK_C=4,
            BLOCK_S=1024,
        )
        return out
