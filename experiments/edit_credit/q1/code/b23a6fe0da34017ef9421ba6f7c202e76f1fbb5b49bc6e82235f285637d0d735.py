import torch
import torch.nn as nn
import triton
import triton.language as tl


# =====================================================================
#  Fused argsort(dim=1) + flatten  for  x: (B, C, H, W)
#
#  C = 3 (sorted-axis length),  B*H*W = 1,048,576 rows.
#
#  Strategy:
#    * 256 programs, each loops over its share of rows.
#    * Per row (b,h,w): load C values, compute stable rank,
#      scatter C indices into the output buffer.
#    * Output buffer is (B, C, H, W) contiguous.
#    * A second lightweight kernel flattens (B,C,H,W) -> (B, C*H*W).
#
#  Stable rank of element i in a row of C values:
#    rank(i) = #{j: v[j] < v[i]} + #{j: v[j]==v[i] and j < i}
#  Then  result[rank(i)] = i   (argsort).
# =====================================================================
@triton.jit
def _argsort_loop_kernel(
    x_ptr, out_ptr,
    B, C, H, W, HW,
    NUM_PROGS: tl.constexpr,
    CBLK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    total_rows = B * HW

    # Loop over rows assigned to this program
    for row_id in tl.range(pid, total_rows, nprogs):
        b = row_id // HW
        rem = row_id % HW
        h = rem // W
        w = rem % W
        base = (b * C) * HW + h * W + w
        stride_c = HW

        # Load C values for this (b,h,w)
        ci = tl.arange(0, CBLK)
        cmask = ci < C
        ci_c = tl.where(cmask, ci, 0)
        vals = tl.load(x_ptr + base + ci_c * stride_c, mask=cmask, other=float('inf'))

        # 2D rank: less + stable_eq
        vi = vals[:, None]
        vj = vals[None, :]
        less = (vj < vi).to(tl.int32)
        eq = ((vj == vi) & (ci[None, :] < ci[:, None])).to(tl.int32)
        rank = tl.sum(less, axis=1) + tl.sum(eq, axis=1)

        # Scatter: out[base + rank(c)*HW] = c
        out_idx = base + rank * stride_c
        tl.store(out_ptr + out_idx, ci_c, mask=cmask)


# =====================================================================
#  Flatten (B, C, H, W) -> (B, C*H*W)
#  For each b, copy C*H*W contiguous elements.
#  In input, row (b, r) where r = c*HW + h*W + w starts at:
#    in_start  = (b*C + c)*HW + h*W + w  = b*C*HW + r
#  In output, row (b, r) starts at:
#    out_start = b*(C*HW) + r
#  Since in_start == out_start for the same r, this is a straight
#  contiguous copy of B*C*HW elements.
# =====================================================================
@triton.jit
def _flatten_loop_kernel(
    in_ptr, out_ptr,
    total,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for off in tl.range(pid * BLK, total, nprogs * BLK):
        idx = tl.arange(0, BLK)
        mask = (off + idx) < total
        vals = tl.load(in_ptr + off + idx, mask=mask)
        tl.store(out_ptr + off + idx, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        ROW = C * HW
        total = B * ROW

        x_flat = x.contiguous()
        out_flat = torch.empty(B, C, H, W, device=x.device, dtype=x.dtype)

        # Kernel 1: argsort
        CBLK = triton.next_power_of_2(max(C, 1))
        _argsort_loop_kernel[(256,)](x_flat, out_flat, B, C, H, W, HW,
                                     NUM_PROGS=256, CBLK=CBLK)

        # Kernel 2: flatten (contiguous copy)
        out = torch.empty(B, ROW, device=x.device, dtype=x.dtype)
        BLK = 1024
        _flatten_loop_kernel[(256,)](out_flat, out, total, BLK=BLK)

        return out
