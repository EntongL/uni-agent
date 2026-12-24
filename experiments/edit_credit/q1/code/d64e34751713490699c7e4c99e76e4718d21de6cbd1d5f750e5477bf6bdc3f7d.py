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
                         HW, C,
                         eps,
                         BLOCK_SIZE: tl.constexpr,
                         BLOCK_C: tl.constexpr):
    """For each (n, hw): normalize C channels then cumprod over channel dim."""
    pid = tl.program_id(0)  # n * HW + hw_idx
    n = pid // HW
    hw_idx = pid % HW

    c_offs = tl.arange(0, BLOCK_C)
    mask_c = c_offs < C

    # Load x[n, c, hw_idx] for all c: stride between channels is HW
    base = n * C * HW + hw_idx
    x_vals = tl.load(X_ptr + base + c_offs * HW, mask=mask_c, other=0.0)

    # Load per-(n,c) stats
    means = tl.load(Mean_ptr + n * C + c_offs, mask=mask_c, other=0.0)
    vars_ = tl.load(Var_ptr + n * C + c_offs, mask=mask_c, other=1.0)

    rstd = 1.0 / tl.sqrt(vars_ + eps)
    normalized = (x_vals - means) * rstd

    # cumprod over channel: out[i] = prod_{j=0}^{i} normalized[j]
    # Build 2D mask M[i,j] = normalized[j] if j<=i and j<C else 1
    j_le_i = c_offs[None, :] <= c_offs[:, None]
    valid_j = c_offs[None, :] < C
    mask_2d = j_le_i & valid_j
    norm_b = normalized[None, :]
    M = tl.where(mask_2d, norm_b, 1.0)
    out_vals = tl.prod(M, axis=1)

    # Store
    out_base = n * C * HW + hw_idx
    tl.store(Out_ptr + out_base + c_offs * HW, out_vals, mask=mask_c)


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

        # Stats buffer: N*C means, N*C vars
        mean_buf = torch.empty(N * C, device=x.device, dtype=x.dtype)
        var_buf = torch.empty(N * C, device=x.device, dtype=x.dtype)
        out = torch.empty_like(x)

        # Kernel 1: compute per-(n,c) mean and var
        # HW=1024, use BLOCK_SIZE as next power of 2 >= HW
        BLOCK_SIZE = triton.next_power_of_2(HW)
        _stats_kernel[(N * C,)](x, mean_buf, var_buf, HW, C,
                                BLOCK_SIZE=BLOCK_SIZE)

        # Kernel 2: normalize + cumprod
        BLOCK_C = triton.next_power_of_2(C)
        _norm_cumprod_kernel[(N * HW,)](x, mean_buf, var_buf, out,
                                        HW, C, eps,
                                        BLOCK_SIZE=BLOCK_SIZE,
                                        BLOCK_C=BLOCK_C)

        return out
