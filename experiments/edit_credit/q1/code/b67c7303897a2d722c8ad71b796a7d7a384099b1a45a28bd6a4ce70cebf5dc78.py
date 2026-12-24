import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_reduce_kernel(
    x_ptr, mean_ptr, rstd_ptr,
    C, HW, channels_per_group,
    BLOCK: tl.constexpr,
):
    # one program per (N, G) group: reduce over all channels in the group
    pid = tl.program_id(0)
    n = pid // channels_per_group
    g = pid % channels_per_group

    c_start = g * channels_per_group
    x_base = x_ptr + n * C * HW + c_start * HW

    sum_val = 0.0
    sumsq_val = 0.0
    for c in range(c_start, c_start + channels_per_group):
        offs = tl.arange(0, BLOCK)
        for h0 in range(0, HW, BLOCK):
            idx = h0 + offs
            mask = idx < HW
            v = tl.load(x_base + (c - c_start) * HW + idx, mask=mask, other=0.0).to(tl.float32)
            sum_val += tl.sum(v)
            sumsq_val += tl.sum(v * v)

    count = channels_per_group * HW
    mean = sum_val / count
    var = sumsq_val / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + 1e-5)

    tl.store(mean_ptr + pid, mean)
    tl.store(rstd_ptr + pid, rstd)


@triton.jit
def _gn_apply_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr, mean_ptr, rstd_ptr,
    C, HW, channels_per_group,
    BLOCK: tl.constexpr,
):
    # grid: (N*G, num_hw_blocks): normalize each group, apply per-channel affine
    pid_ng = tl.program_id(0)
    pid_hw = tl.program_id(1)
    n = pid_ng // channels_per_group
    g = pid_ng % channels_per_group

    mean = tl.load(mean_ptr + pid_ng)
    rstd = tl.load(rstd_ptr + pid_ng)

    x_base = x_ptr + n * C * HW + g * channels_per_group * HW
    out_base = out_ptr + n * C * HW + g * channels_per_group * HW

    offs = tl.arange(0, BLOCK)
    idx = pid_hw * BLOCK + offs
    mask = idx < HW
    for c in range(channels_per_group):
        w = tl.load(w_ptr + g * channels_per_group + c)
        b = tl.load(b_ptr + g * channels_per_group + c)
        ptr = c * HW + idx
        v = tl.load(x_base + ptr, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        tl.store(out_base + ptr, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.group_norm1 = nn.GroupNorm(num_groups, num_channels)
        self.group_norm2 = nn.GroupNorm(num_groups, num_channels)

    def _gn(self, x, gn):
        N, C, H, W = x.shape
        G = gn.num_groups
        HW = H * W
        cpg = C // G

        x2d = x.contiguous()
        mean = torch.empty(N * G, dtype=torch.float32, device=x.device)
        rstd = torch.empty(N * G, dtype=torch.float32, device=x.device)

        _gn_reduce_kernel[(N * G,)](
            x2d, mean, rstd, C, HW, cpg, BLOCK=1024,
        )

        out = torch.empty_like(x2d)
        num_hw_blocks = triton.cdiv(HW, 1024)
        _gn_apply_kernel[(N * G, num_hw_blocks)](
            x2d, gn.weight, gn.bias, out, mean, rstd,
            C, HW, cpg, BLOCK=1024,
        )
        return out

    def forward(self, x):
        x = self._gn(x, self.group_norm1)
        x = self._gn(x, self.group_norm2)
        return x
