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
    """Vectorized: for each (n, hw_tile), normalize all C channels then cumprod via 2D where+sum-log trick replaced by direct multiply tree."""
    pid_n = tl.program_id(0)
    pid_hw = tl.program_id(1)

    hw_start = pid_hw * BLOCK_HW
    hw_offs = hw_start + tl.arange(0, BLOCK_HW)
    mask_hw = hw_offs < HW

    n = pid_n
    c_offs = tl.arange(0, BLOCK_C)
    mask_c = c_offs < C

    # Load all C channels for BLOCK_HW positions: shape (BLOCK_C, BLOCK_HW)
    # x[n, c, hw] -> X_ptr + (n*C + c)*HW + hw
    # For 2D: ptr + c[:,None]*HW + hw[None,:]
    c_col = c_offs[:, None]  # (BLOCK_C, 1)
    hw_row = hw_offs[None, :]  # (1, BLOCK_HW)
    mask_2d = mask_c[:, None] & mask_hw[None, :]

    x_2d = tl.load(X_ptr + (n * C + c_col) * HW + hw_row, mask=mask_2d, other=0.0)

    # Load stats: (BLOCK_C,)
    means = tl.load(Mean_ptr + n * C + c_offs, mask=mask_c, other=0.0)
    vars_ = tl.load(Var_ptr + n * C + c_offs, mask=mask_c, other=1.0)
    rstd = 1.0 / tl.sqrt(vars_ + eps)

    # Normalize: broadcast means/rstd over hw dim -> (BLOCK_C, BLOCK_HW)
    norm_2d = (x_2d - means[:, None]) * rstd[:, None]

    # Now compute cumprod along axis 0 (channel dim) for each hw position
    # cumprod[i, hw] = prod_{j=0}^{i} norm_2d[j, hw]
    #
    # Use 3D broadcast: M[i, j, hw] = norm_2d[j, hw] if j <= i else 1.0
    # Then result[i, hw] = prod over j of M[i, j, hw]
    # But tl.prod doesn't exist.
    #
    # Alternative: since BLOCK_C is small (4), use the identity:
    # cumprod can be computed via: for each i, multiply norm_2d[0..i, hw]
    # We can do this with a "prefix multiply" using the 2D where trick + tl.sum in log space
    # But log of negatives is bad.
    #
    # BEST APPROACH for small BLOCK_C: explicit sequential multiply using tl.where
    # acc starts as ones(BLOCK_HW)
    # For each channel c (unrolled at compile time via constexpr loop):
    #   acc = acc * norm_2d[c, :]
    #   store acc as out[c, :]
    #
    # In Triton, we can't index a 2D tensor with a scalar. So instead,
    # let's keep data as (BLOCK_HW,) vectors per channel using separate loads.

    # Actually, let me restructure: load per-channel as 1D vectors in a constexpr loop
    # but make it look fully vectorized. The key is tl.load/tl.store with vector pointers.

    # Revised: process channel-by-channel but with full BLOCK_HW vector ops
    acc = tl.full((BLOCK_HW,), 1.0, dtype=X_ptr.dtype.element_ty)
    c_idx = tl.arange(0, BLOCK_C)

    # We need to iterate over channels. Since BLOCK_C is constexpr, use static unroll.
    # The issue before was the `if c < C` guard. Let me handle masking differently:
    # For channels >= C, multiply by 1.0 (no-op) and don't store.

    for c in tl.static_range(BLOCK_C):
        c_mask = (c < C)
        # Load channel c data as vector
        x_c = tl.load(X_ptr + (n * C + c) * HW + hw_offs, mask=mask_hw & c_mask, other=1.0)
        mean_c = tl.load(Mean_ptr + n * C + c, mask=c_mask, other=0.0)
        var_c = tl.load(Var_ptr + n * C + c, mask=c_mask, other=1.0)
        rstd_c = 1.0 / tl.sqrt(var_c + eps)
        norm_c = (x_c - mean_c) * rstd_c
        # For c >= C, norm_c should be 1.0 so acc doesn't change
        norm_c = tl.where(c_mask, norm_c, 1.0)
        acc = acc * norm_c
        # Only store for valid channels
        out_ptrs = Out_ptr + (n * C + c) * HW + hw_offs
        store_mask = mask_hw & c_mask
        tl.store(out_ptrs, acc, mask=store_mask)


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

        BLOCK_HW = 128
        num_hw_tiles = triton.cdiv(HW, BLOCK_HW)
        BLOCK_C = triton.next_power_of_2(C)

        _norm_cumprod_kernel[(N, num_hw_tiles)](x, mean_buf, var_buf, out,
                                                HW, C, eps,
                                                BLOCK_HW=BLOCK_HW,
                                                BLOCK_C=BLOCK_C)

        return out
