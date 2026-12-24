import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_partial_sum(
    x, C, HW,
    partial,
    NUM_PARTIALS,
    BLOCK: tl.constexpr,
):
    # Grid: (C, NUM_PARTIALS)
    # Each program sums a slice of the channel data.
    c = tl.program_id(0)
    p = tl.program_id(1)

    # Total elements for this channel: C * HW (all batches)
    total = C * HW
    # Each partial handles total / NUM_PARTIALS elements
    chunk = total // NUM_PARTIALS
    start = p * chunk
    end = start + chunk if p < NUM_PARTIALS - 1 else total

    acc_sum = tl.zeros((BLOCK,), dtype=tl.float32)
    acc_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(start, end, BLOCK):
        idx = s + tl.arange(0, BLOCK)
        mask = idx < end
        val = tl.load(x + c * HW + idx, mask=mask, other=0.0).to(tl.float32)
        acc_sum += val
        acc_sq += val * val

    tl.store(partial + (c * NUM_PARTIALS + p) * 2, tl.sum(acc_sum))
    tl.store(partial + (c * NUM_PARTIALS + p) * 2 + 1, tl.sum(acc_sq))


@triton.jit
def _bn_reduce(
    partial, C, NUM_PARTIALS, N, HW,
    eps,
    mean_out, rstd_out,
):
    # Grid: (C,)
    # Reduce partial sums to get final mean and rstd.
    c = tl.program_id(0)
    total = N * HW

    s_sum = tl.zeros((1,), dtype=tl.float32)
    s_sq = tl.zeros((1,), dtype=tl.float32)
    for p in range(0, NUM_PARTIALS):
        s_sum += tl.load(partial + (c * NUM_PARTIALS + p) * 2)
        s_sq += tl.load(partial + (c * NUM_PARTIALS + p) * 2 + 1)

    mean = s_sum / total
    var = s_sq / total - mean * mean
    var = var * total / (total - 1)
    rstd = tl.math.rsqrt(var + eps)

    tl.store(mean_out + c, mean)
    tl.store(rstd_out + c, rstd)


@triton.jit
def _bn_normalize(
    x1, x2, out,
    w1, b1, w2, b2,
    mean1, rstd1, mean2, rstd2,
    N, C1, C2, HW,
    BLOCK: tl.constexpr,
):
    # Grid: (C1 + C2, N)
    pid0 = tl.program_id(0)
    n = tl.program_id(1)

    if pid0 < C1:
        c = pid0
        xptr = x1
        wptr = w1 + c
        bptr = b1 + c
        C_in = C1
        out_c = c
        m = tl.load(mean1 + c)
        r = tl.load(rstd1 + c)
    else:
        c = pid0 - C1
        xptr = x2
        wptr = w2 + c
        bptr = b2 + c
        C_in = C2
        out_c = C1 + c
        m = tl.load(mean2 + c)
        r = tl.load(rstd2 + c)

    w = tl.load(wptr)
    b = tl.load(bptr)
    C_out = C1 + C2
    in_base = (n * C_in + c) * HW
    out_base = (n * C_out + out_c) * HW

    for s0 in range(0, HW, BLOCK):
        s = s0 + tl.arange(0, BLOCK)
        mask = s < HW
        val = tl.load(xptr + in_base + s, mask=mask, other=0.0).to(tl.float32)
        y = (val - m) * r * w + b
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

        NUM_PARTIALS = 8
        BLOCK = 1024

        # Partial sums for x1 and x2
        partial1 = torch.empty(C1 * NUM_PARTIALS * 2, dtype=torch.float32, device=x1.device)
        partial2 = torch.empty(C2 * NUM_PARTIALS * 2, dtype=torch.float32, device=x1.device)

        _bn_partial_sum[(C1, NUM_PARTIALS)](
            x1, C1, HW, partial1, NUM_PARTIALS, BLOCK=BLOCK,
        )
        _bn_partial_sum[(C2, NUM_PARTIALS)](
            x2, C2, HW, partial2, NUM_PARTIALS, BLOCK=BLOCK,
        )

        # Reduce
        mean1 = torch.empty(C1, dtype=torch.float32, device=x1.device)
        rstd1 = torch.empty(C1, dtype=torch.float32, device=x1.device)
        mean2 = torch.empty(C2, dtype=torch.float32, device=x1.device)
        rstd2 = torch.empty(C2, dtype=torch.float32, device=x1.device)

        _bn_reduce[(C1,)](
            partial1, C1, NUM_PARTIALS, N, HW, eps, mean1, rstd1,
        )
        _bn_reduce[(C2,)](
            partial2, C2, NUM_PARTIALS, N, HW, eps, mean2, rstd2,
        )

        # Normalize
        _bn_normalize[(C1 + C2, N)](
            x1, x2, out,
            self.bn1.weight, self.bn1.bias,
            self.bn2.weight, self.bn2.bias,
            mean1, rstd1, mean2, rstd2,
            N, C1, C2, HW,
            BLOCK=BLOCK,
        )
        return out
