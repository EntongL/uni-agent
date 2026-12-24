import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_fwd(
    x_ptr, mid_ptr, out_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    n, num_groups, num_channels, spatial, eps,
    BLOCK: tl.constexpr,
):
    # Single launch handles BOTH GroupNorm layers.
    # Grid is a fixed 256 programs; each program handles one (layer, n, g)
    # and loops over the group's elements in tiles. Out-of-range programs no-op.
    pid = tl.program_id(0)
    n_idx = pid // num_groups
    gg = pid % num_groups

    per = num_channels // num_groups
    n_elems = per * spatial
    c0 = gg * per

    if n_idx < n:
        for layer in range(0, 2):
            if layer == 0:
                src = x_ptr
                dst = mid_ptr
                wp = w1_ptr
                bp = b1_ptr
            else:
                src = mid_ptr
                dst = out_ptr
                wp = w2_ptr
                bp = b2_ptr

            # Accumulate sum and sum of squares over the group.
            s = 0.0
            sq = 0.0
            for start in range(0, n_elems, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                mask = offs < n_elems
                c = offs // spatial
                s_idx = offs % spatial
                row = (n_idx * num_channels + (c0 + c)) * spatial + s_idx
                val = tl.load(src + row, mask=mask, other=0.0).to(tl.float32)
                s += tl.sum(val)
                sq += tl.sum(val * val)

            count = n_elems.to(tl.float32)
            mean = s / count
            var = sq / count - mean * mean
            rstd = 1.0 / tl.sqrt(var + eps)

            # Normalize and apply affine.
            for start in range(0, n_elems, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                mask = offs < n_elems
                c = offs // spatial
                s_idx = offs % spatial
                row = (n_idx * num_channels + (c0 + c)) * spatial + s_idx
                val = tl.load(src + row, mask=mask, other=0.0).to(tl.float32)
                w = tl.load(wp + (c0 + c), mask=mask, other=0.0).to(tl.float32)
                bb = tl.load(bp + (c0 + c), mask=mask, other=0.0).to(tl.float32)
                y = (val - mean) * rstd * w + bb
                tl.store(dst + row, y.to(x_ptr.dtype.element_ty), mask=mask)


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

        mid = torch.empty_like(x)
        out = torch.empty_like(x)
        _group_norm_fwd[(256,)](
            x,
            mid,
            out,
            self.group_norm1.weight,
            self.group_norm1.bias,
            self.group_norm2.weight,
            self.group_norm2.bias,
            n, self.num_groups, self.num_channels, spatial, eps,
            BLOCK=1024,
        )
        return out
