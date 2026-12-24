import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_fwd(
    x_ptr, w_ptr, b_ptr, out_ptr,
    n, num_groups, num_channels, spatial, eps,
    BLOCK: tl.constexpr,
):
    # Grid: (256, num_groups). dim0 = 256 fixed tile programs that loop over
    # their assigned slab of a group via tl.num_programs(0); dim1 = group g.
    tile = tl.program_id(0)
    g = tl.program_id(1)
    ntile = tl.num_programs(0)  # 256

    per = num_channels // num_groups
    n_elems = per * spatial
    c0 = g * per

    # Each tile program recomputes the full group mean/var (redundant but
    # correct; no cross-program barrier in Triton), then stores its own slab.
    s = 0.0
    sq = 0.0
    for n_idx in range(0, n):
        for start in range(0, n_elems, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < n_elems
            c = offs // spatial
            s_idx = offs % spatial
            row = (n_idx * num_channels + (c0 + c)) * spatial + s_idx
            val = tl.load(x_ptr + row, mask=mask, other=0.0).to(tl.float32)
            s += tl.sum(val)
            sq += tl.sum(val * val)

    count = (n_elems * n).to(tl.float32)
    mean = s / count
    var = sq / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # This tile program stores its slab: starts at tile*BLOCK, steps by
    # ntile*BLOCK, covering the whole group collectively with the 256 tiles.
    for start in range(tile * BLOCK, n_elems, ntile * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elems
        c = offs // spatial
        s_idx = offs % spatial
        w = tl.load(w_ptr + (c0 + c), mask=mask, other=0.0).to(tl.float32)
        bb = tl.load(b_ptr + (c0 + c), mask=mask, other=0.0).to(tl.float32)
        for n_idx in range(0, n):
            row = (n_idx * num_channels + (c0 + c)) * spatial + s_idx
            val = tl.load(x_ptr + row, mask=mask, other=0.0).to(tl.float32)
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
        _group_norm_fwd[(256, self.num_groups)](
            x,
            self.group_norm1.weight,
            self.group_norm1.bias,
            out1,
            n, self.num_groups, self.num_channels, spatial, eps,
            BLOCK=256,
        )

        out2 = torch.empty_like(out1)
        _group_norm_fwd[(256, self.num_groups)](
            out1,
            self.group_norm2.weight,
            self.group_norm2.bias,
            out2,
            n, self.num_groups, self.num_channels, spatial, eps,
            BLOCK=256,
        )
        return out2
