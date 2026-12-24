import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(X, mean_out, rstd_out,
                     HW, C, eps,
                     BLOCK_S: tl.constexpr):
    pid = tl.program_id(0)  # n * C + c
    n = pid // C
    c = pid % C
    base = X + n * C * HW + c * HW
    total = tl.zeros((BLOCK_S,), dtype=tl.float64)
    total_sq = tl.zeros((BLOCK_S,), dtype=tl.float64)
    for s0 in tl.range(0, HW, BLOCK_S):
        offs = s0 + tl.arange(0, BLOCK_S)
        mask = offs < HW
        vals = tl.load(base + offs, mask=mask, other=0.0).to(tl.float64)
        total += tl.where(mask, vals, 0.0)
        total_sq += tl.where(mask, vals * vals, 0.0)
    total_s = tl.sum(total)
    total_sq_s = tl.sum(total_sq)
    hw_f = tl.cast(HW, tl.float64)
    mean = total_s / hw_f
    var = total_sq_s / hw_f - mean * mean
    rstd = 1.0 / tl.sqrt(var + tl.cast(eps, tl.float64))
    tl.store(mean_out + pid, tl.cast(mean, X.dtype.element_ty))
    tl.store(rstd_out + pid, tl.cast(rstd, X.dtype.element_ty))


@triton.jit
def _gn_cumprod_kernel(X, Y, mean_ptr, rstd_ptr,
                       HW, C, eps,
                       BLOCK_S: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = offs_s < HW

    acc = tl.full((BLOCK_S,), 1.0, dtype=X.dtype.element_ty)
    for c in tl.range(0, C):
        base = X + pid_n * C * HW + c * HW
        vals = tl.load(base + offs_s, mask=mask_s)
        mean_c = tl.load(mean_ptr + pid_n * C + c)
        rstd_c = tl.load(rstd_ptr + pid_n * C + c)
        norm = (vals - mean_c) * rstd_c
        acc = acc * norm
        ybase = Y + pid_n * C * HW + c * HW
        tl.store(ybase + offs_s, acc, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        dev = x.device
        eps = self.eps

        mean_buf = torch.empty(N * C, device=dev, dtype=x.dtype)
        rstd_buf = torch.empty(N * C, device=dev, dtype=x.dtype)

        # stats kernel: one program per (n, c)
        BLOCK_S1 = 1024
        # ensure BLOCK_S1 >= HW? We loop, so BLOCK_S1 can be <= HW. Use power of 2.
        # HW may not be power of 2; loop handles masking.
        _gn_stats_kernel[(N * C,)](x, mean_buf, rstd_buf, HW, C, eps,
                                   BLOCK_S=BLOCK_S1)

        y = torch.empty_like(x)
        BLOCK_S2 = 128
        grid2 = (N, triton.cdiv(HW, BLOCK_S2))
        _gn_cumprod_kernel[grid2](x, y, mean_buf, rstd_buf, HW, C, eps,
                                  BLOCK_S=BLOCK_S2)
        return y
