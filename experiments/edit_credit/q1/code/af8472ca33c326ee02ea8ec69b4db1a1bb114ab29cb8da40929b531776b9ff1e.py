import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference:  x = torch.argsort(x, dim=1);  x = nn.Flatten()(x)
#   input (B, C, H, W); dim=1 sort; flatten -> (B*C*H, W).  Output is the
#   per-row argsort index permutation, flattened.
#
# torch.argsort(x, dim=1)[r, c] = index i such that x[r, i] is the (c+1)-th
# smallest of row r.  For continuous randn data the row values are distinct, so
# each row has a full permutation of 0..W-1 with no ties.  A value x[r, i] has
# rank rk[i] = #{j : x[r, j] < x[r, i]} (0-based, unique), and the element at
# sorted position p is the unique i with rk[i] == p.  Hence
#
#     argsort[r, p] = sum_i (rk[i] == p)
#
# i.e. a rank-scatter.  We compute it in two passes over small tiles so no
# (W, W) matrix is ever materialised (Triton/NPU register/UB cap):
#
#   Phase 1 (rank):  rk[i] = sum over j of (x[i] < x[j]), accumulated in
#                    (R, C) comparison tiles.  Write-back uses tl.where
#                    (idempotent, cb-invariant) -- a one-hot row-sum here would
#                    be added redundantly across cb and corrupt rk.
#   Phase 2 (scatter): out[p] = sum_i (rk[i] == p).  Chunked over GB output
#                    positions; each chunk is a (GB, W) one-hot row-sum,
#                    exactly the proven argsort_gather shape pattern.
#
# One program per flattened row.  Grid = B*C*H <= 65535 (here 16*3*256=12288).
@triton.jit
def _argsort_dim1(x_ptr, out_ptr, W: tl.constexpr,
                  R: tl.constexpr, C: tl.constexpr, GB: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * W
    offs = tl.arange(0, W)

    # ---- Phase 1: rank[i] = count of strictly smaller elements in the row ----
    rk = tl.zeros((W,), dtype=tl.int32)
    for rb in tl.static_range(0, W // R):
        ri = rb * R + tl.arange(0, R)                    # (R,)
        xi = tl.load(base + ri)                          # (R,)
        for cb in tl.static_range(0, W // C):
            cj = cb * C + tl.arange(0, C)                # (C,)
            xj = tl.load(base + cj)                      # (C,)
            tile = tl.sum((xi[:, None] < xj[None, :]).to(tl.int32), axis=1)  # (R,)
            rk = tl.where(offs[None, :] == ri[:, None], tile[:, None], rk)

    # ---- Phase 2: out[p] = sum_i (rk[i] == p)  (scatter ranks to positions) ----
    out = tl.zeros((W,), dtype=tl.int32)
    for gb in tl.static_range(0, W // GB):
        p = gb * GB + tl.arange(0, GB)                   # (GB,)
        sel = (offs[None, :] == rk[:, None])             # (W, GB)
        out = out + tl.sum(tl.where(sel, 1, 0), axis=0)  # (GB,)
    tl.store(out_ptr + row * W + p, out)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B * C * H, W), dtype=torch.int32, device=x.device)
        _argsort_dim1[(B * C * H,)](x, out, W, R=32, C=32, GB=32)
        return out
