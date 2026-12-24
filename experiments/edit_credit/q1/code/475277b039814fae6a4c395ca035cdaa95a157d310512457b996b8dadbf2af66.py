import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x1, x2, out,
    w1, b1, w2, b2,
    H, W, N,
    F1, F2,
    eps,
    BLOCK: tl.constexpr,
):
    # Grid: (F1 + F2, N). Each program handles one (feature, batch) plane.
    pid_f = tl.program_id(0)
    pid_n = tl.program_id(1)

    # total spatial elements per plane = H * W
    HW = H * W
    # offset into spatial dim
    offs = tl.arange(0, BLOCK)

    if pid_f < F1:
        f = pid_f
        base = (pid_n * F1 + f) * HW
        xptr = x1 + base
        wptr = w1 + f
        bptr = b1 + f
        optr = out + (pid_n * (F1 + F2) + f) * HW
        n_samples = N
        total = n_samples * HW
    else:
        f = pid_f - F1
        base = (pid_n * F2 + f) * HW
        xptr = x2 + base
        wptr = w2 + f
        bptr = b2 + f
        optr = out + (pid_n * (F1 + F2) + F1 + f) * HW
        n_samples = N
        total = n_samples * HW

    # Compute mean and variance over batch dim (N) for this feature plane.
    # We accumulate sum and sumsq over all N*HW elements.
    acc_sum = tl.zeros((BLOCK,), dtype=tl.float32)
    acc_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, total, BLOCK):
        idx = start + offs
        mask = idx < total
        # gather from the n planes of this feature
        # index mapping: idx -> n = idx // HW, s = idx % HW
        n = idx // HW
        s = idx % HW
        # x layout: [N, F, HW] so element (n, f, s) is at n*F*HW + f*HW + s
        if pid_f < F1:
            addr = n * F1 * HW + f * HW + s
        else:
            addr = n * F2 * HW + f * HW + s
        val = tl.load(xptr + (addr - base), mask=mask, other=0.0).to(tl.float32)
        acc_sum += val
        acc_sq += val * val

    mean = tl.sum(acc_sum) / total
    var = tl.sum(acc_sq) / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    w = tl.load(wptr)
    b = tl.load(bptr)

    # Write normalized output
    for start in range(0, HW, BLOCK):
        s = start + offs
        mask = s < HW
        # read current plane's data
        if pid_f < F1:
            addr = pid_n * F1 * HW + f * HW + s
        else:
            addr = pid_n * F2 * HW + f * HW + s
        val = tl.load(xptr + (addr - base), mask=mask, other=0.0).to(tl.float32)
        y = (val - mean) * rstd * w + b
        tl.store(optr + s, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        N, F1, H, W = x1.shape
        F2 = x2.shape[1]
        out = torch.empty((N, F1 + F2, H, W), dtype=x1.dtype, device=x1.device)

        eps = self.bn1.eps

        grid = (F1 + F2, N)
        BLOCK = 1024
        _bn_cat_kernel[grid](
            x1, x2, out,
            self.bn1.weight, self.bn1.bias,
            self.bn2.weight, self.bn2.bias,
            H, W, N, F1, F2, eps,
            BLOCK=BLOCK,
        )
        return out
