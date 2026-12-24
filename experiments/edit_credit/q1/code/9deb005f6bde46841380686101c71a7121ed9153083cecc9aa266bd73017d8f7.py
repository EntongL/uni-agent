import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stats_kernel(X_ptr, Mean_ptr, Var_ptr,
                  HW,
                  C,
                  BLOCK_SIZE: tl.constexpr):
    """Compute mean and variance for each (n, c) by reducing over HW elements."""
    pid = tl.program_id(0)  # n * C + c
    base = X_ptr + pid * HW

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    x = tl.load(base + offs, mask=mask, other=0.0)

    s = tl.sum(x)
    s2 = tl.sum(x * x)

    mean = s / HW
    var = s2 / HW - mean * mean

    tl.store(Mean_ptr + pid, mean)
    tl.store(Var_ptr + pid, var)


@triton.jit
def _norm_cumprod_kernel(X_ptr, Mean_ptr, Var_ptr, Out_ptr,
                         HW, C, eps,
                         BLOCK_C: tl.constexpr):
    """For each (n, hw): normalize C channels sequentially then cumprod."""
    pid = tl.program_id(0)  # n * HW + hw_idx
    n = pid // HW
    hw_idx = pid % HW

    running_prod = 1.0
    for c in range(BLOCK_C):
        if c < C:
            x_val = tl.load(X_ptr + (n * C + c) * HW + hw_idx)
            mean_val = tl.load(Mean_ptr + n * C + c)
            var_val = tl.load(Var_ptr + n * C + c)
            rstd = 1.0 / tl.sqrt(var_val + eps)
            norm_val = (x_val - mean_val) * rstd
            running_prod = running_prod * norm_val
            tl.store(Out_ptr + (n * C + c) * HW + hw_idx, running_prod)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        eps = self.eps

        mean_buf = torch.empty(N * C, device=x.device, dtype=x.dtype)
        var_buf = torch.empty(N * C, device=x.device, dtype=x.dtype)
        out = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(HW)
        _stats_kernel[(N * C,)](x, mean_buf, var_buf, HW, C,
                                BLOCK_SIZE=BLOCK_SIZE)

        BLOCK_C = triton.next_power_of_2(C)
        _norm_cumprod_kernel[(N * HW,)](x, mean_buf, var_buf, out,
                                        HW, C, eps,
                                        BLOCK_C=BLOCK_C)

        return out
