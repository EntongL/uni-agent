import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_reduce(
    x_ptr, sum_ptr, sq_ptr,
    C, HW, channels_per_group,
    eps,
    BLOCK: tl.constexpr,
):
    # Grid: (N*C,). One program per (N, C) channel. The channel is a
    # contiguous HW block. We accumulate the channel's sum and sumsq, then
    # atomically add them into the owning group's running total.
    pid = tl.program_id(0)
    G = C // channels_per_group
    n = pid // C
    c = pid % C
    g = c // channels_per_group

    base = x_ptr + pid * HW
    offs = tl.arange(0, BLOCK)
    s = 0.0
    sq = 0.0
    for start in range(0, HW, BLOCK):
        idx = start + offs
        mask = idx < HW
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(v)
        sq += tl.sum(v * v)

    tl.atomic_add(sum_ptr + n * G + g, s)
    tl.atomic_add(sq_ptr + n * G + g, sq)


@triton.jit
def _gn_apply(
    x_ptr, w_ptr, b_ptr, out_ptr, sum_ptr, sq_ptr,
    C, HW, channels_per_group,
    eps,
    BLOCK: tl.constexpr,
):
    # Grid: (N*C,). One program per (N, C) channel. It reads the group's
    # accumulated sums, derives mean/rstd, then normalizes the channel.
    pid = tl.program_id(0)
    G = C // channels_per_group
    n = pid // C
    c = pid % C
    g = c // channels_per_group

    s = tl.load(sum_ptr + n * G + g)
    sq = tl.load(sq_ptr + n * G + g)
    count = channels_per_group * HW
    mean = s / count
    var = sq / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + c).to(tl.float32)
    bb = tl.load(b_ptr + c).to(tl.float32)

    base = x_ptr + pid * HW
    obase = out_ptr + pid * HW
    offs = tl.arange(0, BLOCK)
    for start in range(0, HW, BLOCK):
        idx = start + offs
        mask = idx < HW
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + bb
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
        NG = N * gn.num_groups
        x = x.contiguous()

        sum_buf = torch.zeros(NG, dtype=torch.float32, device=x.device)
        sq_buf = torch.zeros(NG, dtype=torch.float32, device=x.device)
        _gn_reduce[(N * C,)](x, sum_buf, sq_buf, C, HW, cpg, 1e-5, BLOCK=1024)

        out = torch.empty_like(x)
        _gn_apply[(N * C,)](
            x, gn.weight, gn.bias, out, sum_buf, sq_buf, C, HW, cpg, 1e-5,
            BLOCK=1024,
        )
        return out

    def forward(self, x):
        x = self._gn(x, self.group_norm1)
        x = self._gn(x, self.group_norm2)
        return x
