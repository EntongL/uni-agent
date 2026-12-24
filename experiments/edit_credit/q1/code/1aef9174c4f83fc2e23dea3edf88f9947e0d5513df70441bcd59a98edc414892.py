import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_log2_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                            batch_size, num_channels, num_groups, height, width,
                            eps,
                            C_per_group,
                            BLOCK_SIZE: tl.constexpr):
    batch = tl.program_id(0)
    group = tl.program_id(1)

    # channel range for this group
    c_start = group * C_per_group
    c_end = c_start + C_per_group

    spatial = height * width

    # compute mean and variance over channels in group and spatial dims
    # elements per (channel) = spatial
    # total elements = C_per_group * spatial
    total_elems = C_per_group * spatial

    # sum and sumsq
    total_sum = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
    total_sq = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)

    base_row_off = batch * (num_channels * spatial)
    for c_off in tl.range(c_start, c_end):
        # pointer for channel c_off across spatial
        row_base = base_row_off + c_off * spatial
        for sp_start in tl.range(0, spatial, BLOCK_SIZE):
            sp_offs = sp_start + tl.arange(0, BLOCK_SIZE)
            mask = sp_offs < spatial
            vals = tl.load(x_ptr + row_base + sp_offs, mask=mask)
            y = tl.log2(vals)
            total_sum += tl.sum(y)
            total_sq += tl.sum(y * y)

    mean = total_sum / total_elems
    var = total_sq / total_elems - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # normalized rewrite pass
    for c_off in tl.range(c_start, c_end):
        g_local = c_off - c_start  # index within group, not used separately
        gamma = tl.load(weight_ptr + c_off)
        beta = tl.load(bias_ptr + c_off)
        row_base = base_row_off + c_off * spatial
        for sp_start in tl.range(0, spatial, BLOCK_SIZE):
            sp_offs = sp_start + tl.arange(0, BLOCK_SIZE)
            mask = sp_offs < spatial
            idx = row_base + sp_offs
            y = tl.log2(tl.load(x_ptr + idx, mask=mask))
            y_norm = (y - mean) * rstd
            y_out = y_norm * gamma + beta
            tl.store(out_ptr + idx, y_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.weight = torch.ones(num_channels)
        self.bias = torch.zeros(num_channels)

    def forward(self, x):
        batch_size, num_channels, height, width = x.shape
        C_per_group = num_channels // self.num_groups
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (batch_size, self.num_groups)
        # transfer weight/bias to x's device
        w = self.weight.to(x.device)
        b = self.bias.to(x.device)
        _group_norm_log2_kernel[grid](x, w, b, out,
                                      batch_size, num_channels, self.num_groups, height, width,
                                      self.eps,
                                      C_per_group,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
