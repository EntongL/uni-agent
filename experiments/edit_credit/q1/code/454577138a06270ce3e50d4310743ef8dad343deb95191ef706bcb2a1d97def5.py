import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fused_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C, HW, channels_per_group,
    BLOCK: tl.constexpr,
):
    # one program per (N, C) channel: reduce over HW then normalize + affine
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

    w = tl.load(w_ptr + c)
    b = tl.load(b_ptr + c)
    obase = out_ptr + pid * HW
    for h0 in range(0, HW, BLOCK):
        idx = h0 + offs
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
        out = torch.empty_like(x2d)
        _gn_fused_kernel[(N * C,)](
            x2d, gn.weight, gn.bias, out,
            C, HW, cpg, BLOCK=1024,
        )
        return out

    def forward(self, x):
        x = self._gn(x, self.group_norm1)
        x = self._gn(x, self.group_norm2)
        return x
