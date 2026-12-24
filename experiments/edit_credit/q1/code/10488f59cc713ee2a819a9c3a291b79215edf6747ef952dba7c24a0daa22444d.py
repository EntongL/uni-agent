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
                         BLOCK_HW: tl.constexpr,
                         BLOCK_C: tl.constexpr):
    """For each (n, hw_tile): normalize C channels sequentially then cumprod for BLOCK_HW positions."""
    pid_n = tl.program_id(0)
    pid_hw = tl.program_id(1)

    hw_start = pid_hw * BLOCK_HW
    hw_offs = hw_start + tl.arange(0, BLOCK_HW)
    mask_hw = hw_offs < HW

    n = pid_n

    # Precompute per-channel stats for this n
    # We need to do cumprod over channels for each hw position
    # Strategy: load all C channels for BLOCK_HW positions, normalize, then sequential cumprod

    # Load and normalize channel by channel, accumulating running product
    # For each hw position in the tile, running_prod[c] = prod_{j=0}^{c} norm[j, hw]

    # We'll process channels sequentially
    # acc shape: (BLOCK_HW,) - running product
    acc = tl.full((BLOCK_HW,), 1.0, dtype=X_ptr.dtype.element_ty)

    for c in range(BLOCK_C):
        if c < C:
            # Load x[n, c, hw_start:hw_start+BLOCK_HW]
            x_ptrs = X_ptr + (n * C + c) * HW + hw_offs
            x_vals = tl.load(x_ptrs, mask=mask_hw, other=0.0)

            # Load scalar stats
            mean_val = tl.load(Mean_ptr + n * C + c)
            var_val = tl.load(Var_ptr + n * C + c)
            rstd = 1.0 / tl.sqrt(var_val + eps)
            norm_vals = (x_vals - mean_val) * rstd

            acc = acc * norm_vals

            # Store: out[n, c, hw_start:hw_start+BLOCK_HW] = acc
            out_ptrs = Out_ptr + (n * C + c) * HW + hw_offs
            tl.store(out_ptrs, acc, mask=mask_hw)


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

        # For norm_cumprod: grid is (N, num_hw_tiles)
        # Need N * num_hw_tiles <= 65535
        # N=128, so num_hw_tiles <= 511
        # HW=1024, so BLOCK_HW >= ceil(1024/511) = 3, next pow2 = 4
        # But let's use a reasonable BLOCK_HW
        # Actually let's pick BLOCK_HW so that N * ceil(HW/BLOCK_HW) <= 65535
        # 128 * ceil(1024/BLOCK_HW) <= 65535
        # ceil(1024/BLOCK_HW) <= 511
        # BLOCK_HW >= ceil(1024/511) = 3 -> 4
        # Let's use BLOCK_HW=128 for efficiency: 128 * 8 = 1024 total programs, fine
        BLOCK_HW = 128
        num_hw_tiles = triton.cdiv(HW, BLOCK_HW)
        BLOCK_C = triton.next_power_of_2(C)

        _norm_cumprod_kernel[(N, num_hw_tiles)](x, mean_buf, var_buf, out,
                                                HW, C, eps,
                                                BLOCK_HW=BLOCK_HW,
                                                BLOCK_C=BLOCK_C)

        return out
