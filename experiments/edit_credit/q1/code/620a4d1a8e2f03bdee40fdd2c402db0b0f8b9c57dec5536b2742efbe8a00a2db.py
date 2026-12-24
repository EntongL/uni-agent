import torch
import torch.nn as nn
import triton
import triton.language as tl


# =====================================================================
#  Kernel 1: per-row argsort along dim = dim_axis  (ascending, stable)
#
#  The axis size (K) is small for this episode (3).  We process K rows
#  at a time, each row having R elements along the sorted axis.
#  For every row we compute the rank of each axis element with a
#  standard stable-rank formula:
#
#      rank(i) = count(j : v[j] < v[i])  +  count(j : v[j] == v[i] and j < i)
#
#  which gives a 0-based rank.  Writing position k = rank(i) means the
#  result satisfies result[k] = i  (i.e. argsort), matching torch.argsort.
# =====================================================================
@triton.jit
def _argsort_kernel(
    x_ptr,          # input tensor  (contiguous)
    out_ptr,        # output tensor (contiguous)
    B,              # number of rows
    R,              # row length  (= K, the sorted-axis size)
    s_out_row,      # output row stride in elements
    K: tl.constexpr,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    b0 = pid * K
    if b0 >= B:
        return

    row_off = b0 * R

    # ---- load K rows of R values ----
    rk = tl.arange(0, K)
    rk_mask = rk < K
    rk = tl.where(rk_mask, rk, 0)
    r0 = tl.arange(0, BLK)
    r0_mask = r0 < R
    r0 = tl.where(r0_mask, r0, 0)
    xrow = tl.load(x_ptr + (row_off + rk[:, None] * R + r0[None, :]),
                   mask=rk_mask[:, None] & r0_mask[None, :], other=float('inf'))

    # ---- stable rank of each axis element within its row ----
    less = (xrow[None, :, :] < xrow[:, None, :]).to(tl.int32)          # [K, K, BLK]
    eq   = (xrow[None, :, :] == xrow[:, None, :])                      # [K, K, BLK]
    eq   = eq & (rk[None, None, :] < rk[:, None, :])                   # stable tie-break
    eq   = eq.to(tl.int32)
    rank = tl.sum(less, axis=1) + tl.sum(eq, axis=1)                   # [K, BLK]

    # ---- scatter: out[row, rank] = axis_index ----
    r0c = tl.arange(0, BLK)
    r0c_mask = r0c < R
    r0c = tl.where(r0c_mask, r0c, 0)
    out_row = out_ptr + rk * s_out_row + rank
    tl.store(out_row, rk[:, None], mask=r0c_mask[None, :] & rk_mask[:, None])


# =====================================================================
#  Kernel 2: flatten a 4-D tensor  (B, C, H, W)  ->  (B, C*H*W)
#  row r = c*H*W + h*W + w   in the input
#  row r = c*H*W + h*W + w   in the output   (same linear index)
# =====================================================================
@triton.jit
def _flatten4_kernel(
    in_ptr, out_ptr,
    B, H, W, HW,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // HW
    r = pid % HW
    offs = tl.arange(0, BLK)
    vals = tl.load(in_ptr + (b * HW + r) * BLK + offs)
    tl.store(out_ptr + (b * HW + r) * BLK + offs, vals)


# =====================================================================
#  ModelNew
# =====================================================================
class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        R = C                       # sorted-axis length
        BHW = B * H * W             # number of rows
        HW = H * W

        x_flat = x.contiguous()
        out_flat = torch.empty(BHW, R, device=x.device, dtype=x.dtype)

        K = 4
        BLK = triton.next_power_of_2(max(R, 1))
        grid1 = (triton.cdiv(BHW, K),)
        _argsort_kernel[grid1](x_flat, out_flat, BHW, R, R, K=K, BLK=BLK)

        out = torch.empty(B, HW * R, device=x.device, dtype=x.dtype)
        BLK2 = triton.next_power_of_2(max(R, 1))
        grid2 = (BHW,)
        _flatten4_kernel[grid2](out_flat, out, B, H, W, HW, BLK=BLK2)

        return out
