import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x1_ptr, x2_ptr, mean_ptr, rstd_ptr,
    n, hw, c1, c2,
    BLOCK: tl.constexpr,
):
    # One program per output channel (c1 + c2 total). Channels < c1 come from
    # x1 (in_channels = c1); the rest come from x2 (in_channels = c2).
    c = tl.program_id(0)
    if c < c1:
        x_ptr = x1_ptr
        in_channels = c1
        cc = c
    else:
        x_ptr = x2_ptr
        in_channels = c2
        cc = c - c1

    acc_sum = tl.zeros((BLOCK,), dtype=tl.float32)
    acc_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for nn in range(0, n):
        base = x_ptr + (nn * in_channels + cc) * hw
        for off in range(0, hw, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < hw
            x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
            acc_sum += x
            acc_sq += x * x
    total = n * hw
    s = tl.sum(acc_sum)
    sq = tl.sum(acc_sq)
    mean = s / total
    var = sq / total - mean * mean
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    tl.store(mean_ptr + c, mean)
    tl.store(rstd_ptr + c, rstd)


@triton.jit
def _bn_apply_kernel(
    x1_ptr, x2_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, mean_ptr, rstd_ptr,
    out_ptr, out_channels, hw, c1, c2,
    BLOCK: tl.constexpr,
):
    # One program per (nn, output_channel).
    nn = tl.program_id(0)
    c = tl.program_id(1)
    if c < c1:
        x_ptr = x1_ptr
        in_channels = c1
        cc = c
        w = tl.load(w1_ptr + cc)
        b = tl.load(b1_ptr + cc)
        out_off = c
    else:
        x_ptr = x2_ptr
        in_channels = c2
        cc = c - c1
        w = tl.load(w2_ptr + cc)
        b = tl.load(b2_ptr + cc)
        out_off = c

    mean = tl.load(mean_ptr + c)
    rstd = tl.load(rstd_ptr + c)

    base = x_ptr + (nn * in_channels + cc) * hw
    out_base = out_ptr + (nn * out_channels + out_off) * hw
    for off in range(0, hw, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < hw
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd * w + b
        tl.store(out_base + idx, y.to(out_base.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)

    def forward(self, x1, x2):
        b, c1, h, w = x1.shape
        c2 = x2.shape[1]
        out_channels = c1 + c2
        hw = h * w
        dev = x1.device

        mean = torch.empty(out_channels, device=dev, dtype=torch.float32)
        rstd = torch.empty(out_channels, device=dev, dtype=torch.float32)

        _bn_stats_kernel[(out_channels,)](
            x1, x2, mean, rstd, b, hw, c1, c2, BLOCK=256,
        )

        out = torch.empty((b, out_channels, h, w), device=dev, dtype=x1.dtype)

        _bn_apply_kernel[(b, out_channels)](
            x1, x2,
            self.bn1.weight, self.bn1.bias,
            self.bn2.weight, self.bn2.bias,
            mean, rstd,
            out, out_channels, hw, c1, c2,
            BLOCK=256,
        )

        return out
