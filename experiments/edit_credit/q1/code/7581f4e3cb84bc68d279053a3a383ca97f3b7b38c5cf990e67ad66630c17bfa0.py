import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x1, x2, mean_out, rstd_out,
    N, HW, F1, F2,
    BLOCK: tl.constexpr,
):
    # Grid: (F1 + F2,)
    # Each program computes mean and rstd for one feature across all N batches.
    pid_f = tl.program_id(0)

    if pid_f < F1:
        f = pid_f
        xptr = x1 + f * HW
        stride = F1 * HW
    else:
        f = pid_f - F1
        xptr = x2 + f * HW
        stride = F2 * HW

    total = N * HW
    acc_sum = tl.zeros((BLOCK,), dtype=tl.float32)
    acc_sq = tl.zeros((BLOCK,), dtype=tl.float32)

    for start in range(0, total, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        # element (n, s) is at n * stride + s
        n = idx // HW
        s = idx % HW
        addr = n * stride + s
        val = tl.load(xptr + addr, mask=mask, other=0.0).to(tl.float32)
        acc_sum += val
        acc_sq += val * val

    mean = tl.sum(acc_sum) / total
    var = tl.sum(acc_sq) / total - mean * mean
    # unbiased variance (BatchNorm training mode uses unbiased=True by default)
    if N > 1:
        var = var * total / (total - 1)
    rstd = tl.math.rsqrt(var + 1e-5)

    tl.store(mean_out + pid_f, mean)
    tl.store(rstd_out + pid_f, rstd)


@triton.jit
def _bn_normalize_kernel(
    x1, x2, out,
    mean, rstd,
    w1, b1, w2, b2,
    N, HW, F1, F2,
    BLOCK: tl.constexpr,
):
    # Grid: (F1 + F2, N)
    pid_f = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs = tl.arange(0, BLOCK)

    if pid_f < F1:
        f = pid_f
        xptr = x1 + (pid_n * F1 + f) * HW
        wptr = w1 + f
        bptr = b1 + f
        optr = out + (pid_n * (F1 + F2) + f) * HW
    else:
        f = pid_f - F1
        xptr = x2 + (pid_n * F2 + f) * HW
        wptr = w2 + f
        bptr = b2 + f
        optr = out + (pid_n * (F1 + F2) + F1 + f) * HW

    m = tl.load(mean + pid_f)
    r = tl.load(rstd + pid_f)
    w = tl.load(wptr)
    b = tl.load(bptr)

    for start in range(0, HW, BLOCK):
        s = start + offs
        mask = s < HW
        val = tl.load(xptr + s, mask=mask, other=0.0).to(tl.float32)
        y = (val - m) * r * w + b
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
        HW = H * W
        out = torch.empty((N, F1 + F2, H, W), dtype=x1.dtype, device=x1.device)

        mean_buf = torch.empty(F1 + F2, dtype=torch.float32, device=x1.device)
        rstd_buf = torch.empty(F1 + F2, dtype=torch.float32, device=x1.device)

        BLOCK = 1024
        _bn_stats_kernel[(F1 + F2,)](
            x1, x2, mean_buf, rstd_buf,
            N, HW, F1, F2,
            BLOCK=BLOCK,
        )
        _bn_normalize_kernel[(F1 + F2, N)](
            x1, x2, out,
            mean_buf, rstd_buf,
            self.bn1.weight, self.bn1.bias,
            self.bn2.weight, self.bn2.bias,
            N, HW, F1, F2,
            BLOCK=BLOCK,
        )
        return out
