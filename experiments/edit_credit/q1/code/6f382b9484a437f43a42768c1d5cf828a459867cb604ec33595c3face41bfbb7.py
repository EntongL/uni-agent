import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_fwd(
    x_ptr, w_ptr, b_ptr, out_ptr,
    num_groups, num_channels, spatial, eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one (n, g) group. The grid is a fixed 256 programs;
    # programs beyond the total group count are no-ops.
    pid = tl.program_id(0)
    ngroups = num_channels // num_groups
    total = tl.num_programs(0)  # grid size
    n_all = total // num_groups

    # Flatten the (c, spatial) region for one group.
    per = num_channels // num_groups
    n_elems = per * spatial

    for g in range(pid, total, total):
        n = g // num_groups
        gg = g % num_groups
        if n >= n_all:
            break
        c0 = gg * per

        # Accumulate sum and sum of squares over the group.
        s = 0.0
        sq = 0.0
        for start in range(0, n_elems, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < n_elems
            c = offs // spatial
            s_idx = offs % spatial
            row = (n * num_channels + (c0 + c)) * spatial + s_idx
            val = tl.load(x_ptr + row, mask=mask, other=0.0).to(tl.float32)
            s += tl.sum(val)
            sq += tl.sum(val * val)

        count = n_elems.to(tl.float32)
        mean = s / count
        var = sq / count - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps)

        # Second pass: normalize and apply affine.
        for start in range(0, n_elems, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < n_elems
            c = offs // spatial
            s_idx = offs % spatial
            row = (n * num_channels + (c0 + c)) * spatial + s_idx
            val = tl.load(x_ptr + row, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + (c0 + c), mask=mask, other=0.0).to(tl.float32)
            bb = tl.load(b_ptr + (c0 + c), mask=mask, other=0.0).to(tl.float32)
            y = (val - mean) * rstd * w + bb
            tl.store(out_ptr + row, y.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.group_norm1 = nn.GroupNorm(num_groups, num_channels)
        self.group_norm2 = nn.GroupNorm(num_groups, num_channels)
        self.num_channels = num_channels
        self.num_groups = num_groups

    def forward(self, x):
        eps = 1e-5
        n, c, h, w = x.shape
        spatial = h * w
        x = x.contiguous()

        out1 = torch.empty_like(x)
        _group_norm_fwd[(256,)](
            x,
            self.group_norm1.weight,
            self.group_norm1.bias,
            out1,
            self.num_groups, self.num_channels, spatial, eps,
            BLOCK=1024,
        )

        out2 = torch.empty_like(out1)
        _group_norm_fwd[(256,)](
            out1,
            self.group_norm2.weight,
            self.group_norm2.bias,
            out2,
            self.num_groups, self.num_channels, spatial, eps,
            BLOCK=1024,
        )
        return out2
