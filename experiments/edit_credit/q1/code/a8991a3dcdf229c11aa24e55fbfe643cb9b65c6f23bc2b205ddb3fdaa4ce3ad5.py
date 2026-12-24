import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_strided(
    x_ptr, mean_ptr, rstd_ptr, n, hw, in_channels,
    BLOCK: tl.constexpr,
):
    # Compute per-channel mean/rstd for NCHW input with strided batches.
    c = tl.program_id(0)
    acc_sum = tl.zeros((BLOCK,), dtype=tl.float32)
    acc_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for nn in range(0, n):
        base = x_ptr + (nn * in_channels + c) * hw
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
    x_ptr, weight_ptr, bias_ptr, mean_ptr, rstd_ptr,
    out_ptr, in_channels, out_channels, hw, out_channel_offset,
    BLOCK: tl.constexpr,
):
    # Each program normalizes one (nn, c) slice over the full HW spatial dims.
    nn = tl.program_id(0)
    c = tl.program_id(1)

    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    mean = tl.load(mean_ptr + c)
    rstd = tl.load(rstd_ptr + c)

    base = x_ptr + (nn * in_channels + c) * hw
    out_base = out_ptr + (nn * out_channels + out_channel_offset + c) * hw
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

        mean1 = torch.empty(c1, device=dev, dtype=torch.float32)
        rstd1 = torch.empty(c1, device=dev, dtype=torch.float32)
        mean2 = torch.empty(c2, device=dev, dtype=torch.float32)
        rstd2 = torch.empty(c2, device=dev, dtype=torch.float32)

        _bn_stats_strided[(c1,)](x1, mean1, rstd1, b, hw, c1, BLOCK=256)
        _bn_stats_strided[(c2,)](x2, mean2, rstd2, b, hw, c2, BLOCK=256)

        out = torch.empty((b, out_channels, h, w), device=dev, dtype=x1.dtype)

        _bn_apply_kernel[(b, c1)](
            x1, self.bn1.weight, self.bn1.bias, mean1, rstd1,
            out, c1, out_channels, hw, 0,
            BLOCK=256,
        )
        _bn_apply_kernel[(b, c2)](
            x2, self.bn2.weight, self.bn2.bias, mean2, rstd2,
            out, c2, out_channels, hw, c1,
            BLOCK=256,
        )

        return out
