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
    # one program per (N, C) channel: accumulate mean/var over HW
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C
    g = c // channels_per_group

    base = x_ptr + pid * HW
    sum_val = 0.0
    sumsq_val = 0.0
    offs = tl.arange(0, BLOCK)
    for h0 in range(0, HW, BLOCK):
        idx = h0 + offs
        mask = idx < HW
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        sum_val += tl.sum(v)
        sumsq_val += tl.sum(v * v)

    count = HW
    mean = sum_val / count
    var = sumsq_val / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + 1e-5)

    tl.store(mean_ptr + n * C + g, mean)
    tl.store(rstd_ptr + n * C + g, rstd)


@triton.jit
def _gn_apply_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr, mean_ptr, rstd_ptr,
    C, HW, channels_per_group,
    BLOCK: tl.constexpr,
):
    # grid: (N*C, num_hw_blocks): elementwise normalize + affine
    pid_nc = tl.program_id(0)
    pid_hw = tl.program_id(1)
    n = pid_nc // C
    c = pid_nc % C
    g = c // channels_per_group

    mean = tl.load(mean_ptr + n * C + g)
    rstd = tl.load(rstd_ptr + n * C + g)
    w = tl.load(w_ptr + c)
    b = tl.load(b_ptr + c)

    base = x_ptr + pid_nc * HW
    obase = out_ptr + pid_nc * HW

    offs = tl.arange(0, BLOCK)
    idx = pid_hw * BLOCK + offs
    mask = idx < HW
    v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
    y = (v - mean) * rstd * w + b
    tl.store(obase + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.group_norm1 = nn.GroupNorm(num_groups, num_channels)
        self.group_norm2 = nn.GroupNorm(num_groups, num_channels)

    def _gn(self, x, gn):
        N, C, H, W = x.shape
        HW = H * W
        cpg = C // gn.num_groups

        x2d = x.contiguous()
        mean = torch.empty(N * C, dtype=torch.float32, device=x.device)
        rstd = torch.empty(N * C, dtype=torch.float32, device=x.device)

        _gn_reduce_kernel[(N * C,)](
            x2d, mean, rstd, C, HW, cpg, BLOCK=1024,
        )

        out = torch.empty_like(x2d)
        num_hw_blocks = triton.cdiv(HW, 1024)
        _gn_apply_kernel[(N * C, num_hw_blocks)](
            x2d, gn.weight, gn.bias, out, mean, rstd,
            C, HW, cpg, BLOCK=1024,
        )
        return out

    def forward(self, x):
        x = self._gn(x, self.group_norm1)
        x = self._gn(x, self.group_norm2)
        return x
