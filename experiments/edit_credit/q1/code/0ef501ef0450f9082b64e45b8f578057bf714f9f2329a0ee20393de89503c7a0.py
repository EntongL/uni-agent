import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats(
    x, C, N, HW,
    BLOCK: tl.constexpr,
):
    # Grid: (C,)
    # Computes batch mean and rstd for each channel.
    # Writes to x[0] reused as scratch? No, we need separate output.
    # Actually, let's just return via a global buffer.
    # This kernel is a placeholder - we'll use a different approach.
    pass


@triton.jit
def _bn2d_compute(
    x1, x2, out,
    w1, b1, w2, b2,
    N, C1, C2, HW,
    eps,
    BLOCK: tl.constexpr,
):
    # Grid: (C1 + C2, N)
    # pid0: channel index (0..C1-1 for x1, C1..C1+C2-1 for x2)
    # pid1: batch index
    # Each program: compute stats for its channel across all N batches, then normalize its (channel, batch) plane.
    # This means stats are computed redundantly N times, but each program is simple.

    pid0 = tl.program_id(0)
    n = tl.program_id(1)

    if pid0 < C1:
        c = pid0
        xptr = x1
        wptr = w1 + c
        bptr = b1 + c
        C_in = C1
        out_c = c
    else:
        c = pid0 - C1
        xptr = x2
        wptr = w2 + c
        bptr = b2 + c
        C_in = C2
        out_c = C1 + c

    # Compute stats: sum over all N*HW elements for this channel
    total = N * HW
    acc_sum = tl.zeros((BLOCK,), dtype=tl.float32)
    acc_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, total, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        val = tl.load(xptr + c * HW + idx, mask=mask, other=0.0).to(tl.float32)
        acc_sum += val
        acc_sq += val * val

    mean = tl.sum(acc_sum) / total
    var = tl.sum(acc_sq) / total - mean * mean
    var = var * total / (total - 1)
    rstd = tl.math.rsqrt(var + eps)

    w = tl.load(wptr)
    b = tl.load(bptr)

    # Normalize this (channel, batch) plane
    C_out = C1 + C2
    in_base = (n * C_in + c) * HW
    out_base = (n * C_out + out_c) * HW
    for s0 in range(0, HW, BLOCK):
        s = s0 + tl.arange(0, BLOCK)
        mask = s < HW
        val = tl.load(xptr + in_base + s, mask=mask, other=0.0).to(tl.float32)
        y = (val - mean) * rstd * w + b
        tl.store(out + out_base + s, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        eps = self.bn1.eps
        out = torch.empty((N, C1 + C2, H, W), dtype=x1.dtype, device=x1.device)

        _bn2d_compute[(C1 + C2, N)](
            x1, x2, out,
            self.bn1.weight, self.bn1.bias,
            self.bn2.weight, self.bn2.bias,
            N, C1, C2, HW, eps,
            BLOCK=1024,
        )
        return out
