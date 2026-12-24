import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    N, C, H, W,
    num_groups,
    eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    NPG = tl.num_programs(0)

    c_per_group = C // num_groups
    group_elems = c_per_group * H * W

    for g in range(pid, num_groups, NPG):
        # ---- pass 1: mean ----
        s1 = tl.zeros([BLOCK], dtype=tl.float32)
        s2 = tl.zeros([BLOCK], dtype=tl.float32)
        base = g * group_elems
        for off in range(0, group_elems, BLOCK):
            idx = base + off + tl.arange(0, BLOCK)
            mask = idx < base + group_elems
            v = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            s1 += v
            s2 += v * v
        total = group_elems
        mean = tl.sum(s1) / total
        var = tl.sum(s2) / total - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps)

        # ---- pass 2: normalize, scale, shift, store ----
        for off in range(0, group_elems, BLOCK):
            idx = base + off + tl.arange(0, BLOCK)
            mask = idx < base + group_elems
            v = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            c = (idx // (H * W))
            w = tl.load(weight_ptr + c, mask=mask, other=1.0).to(tl.float32)
            b = tl.load(bias_ptr + c, mask=mask, other=0.0).to(tl.float32)
            y = (v - mean) * rstd * w + b
            tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.group_norm1 = nn.GroupNorm(num_groups, num_channels)
        self.group_norm2 = nn.GroupNorm(num_groups, num_channels)

    def _run_gn(self, x, weight, bias, eps=1e-5):
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (min(self.num_groups, 256),)
        _group_norm_kernel[grid](
            x,
            weight,
            bias,
            out,
            N, C, H, W,
            self.num_groups,
            eps,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out

    def forward(self, x):
        x = self._run_gn(x, self.group_norm1.weight, self.group_norm1.bias)
        x = self._run_gn(x, self.group_norm2.weight, self.group_norm2.bias)
        return x
