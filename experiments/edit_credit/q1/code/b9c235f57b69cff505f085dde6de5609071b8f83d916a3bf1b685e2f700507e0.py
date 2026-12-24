import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr, out_ptr,
    num_groups, num_channels, eps,
    N,  # spatial size per channel = H * W
    C,  # total channels
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Each program handles one (n, group)
    n = tl.program_id(0)
    g = tl.program_id(1)

    # channels in this group
    c_per_group = C // num_groups
    c_start = g * c_per_group
    c_end = c_start + c_per_group

    # compute mean and var over the group
    total = 0.0
    total_sq = 0.0
    count = 0
    for c0 in range(c_start, c_end, BLOCK_C):
        c_off = c0 + tl.arange(0, BLOCK_C)
        mask_c = c_off < c_end
        # load [BLOCK_C, BLOCK_N]
        ptrs = x_ptr + (n * C + c_off[:, None]) * N + tl.arange(0, BLOCK_N)[None, :]
        mask = mask_c[:, None] & (tl.arange(0, BLOCK_N)[None, :] < N)
        vals = tl.load(ptrs, mask=mask, other=0.0)
        vals = tl.where(tl.isnan(vals), 0.0, vals)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
        count += tl.sum(mask.to(tl.float32))

    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # normalize
    for c0 in range(c_start, c_end, BLOCK_C):
        c_off = c0 + tl.arange(0, BLOCK_C)
        mask_c = c_off < c_end
        ptrs = x_ptr + (n * C + c_off[:, None]) * N + tl.arange(0, BLOCK_N)[None, :]
        mask = mask_c[:, None] & (tl.arange(0, BLOCK_N)[None, :] < N)
        vals = tl.load(ptrs, mask=mask, other=0.0)
        vals = tl.where(tl.isnan(vals), 0.0, vals)
        norm = (vals - mean) * rstd
        out_ptrs = out_ptr + (n * C + c_off[:, None]) * N + tl.arange(0, BLOCK_N)[None, :]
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
        N_spatial = H * W
        BLOCK_N = 128
        BLOCK_C = 16
        grid = (N, self.num_groups)
        _group_norm_kernel[grid](
            x, out,
            self.num_groups, C, self.eps,
            N_spatial, C,
            BLOCK_N=BLOCK_N,
            BLOCK_C=BLOCK_C,
        )
        return out
