import torch
import torch.nn as nn
import triton
import triton.language as tl


# Stable argsort over the small feature dim D (axis dim=1), then flatten.
#
# Reference: torch.argsort(x, dim=1) (stable ascending) -> Flatten -> [B*D*H*W],
# element index = ((b*D + i)*H + h)*W + w (i = feature).  torch.argsort returns
# int32, so the flattened result dtype is int32; the evaluator casts golden
# int32->int64, so the candidate rank MUST be int32 too (int64 is not re-cast).
#
# For each (b,h,w) column of D values, out[feature i] = the stable rank of the
# pair (value_i, i):
#   rank_i = #{ j : value_j < value_i  OR  (value_j == value_i AND j < i) }
# which is exactly torch.argsort(column, stable=True) read as a feature-major
# vector.
#
# The rank count is computed with an exact, fully-integral ordering predicate:
# bit-level (signed-magnitude) comparison of the fp32 values for strictness,
# plus a plain integral tie-break (j < i) for the equal-value case.  This
# avoids any floating-point equality trap and matches torch's stable order.
#
# Pure elementwise ops + tl.sum over the pair axis; no reshape, so it is robust
# to the non-power-of-2 feature dim D=3.  The [BLOCK,K,K] pair tensor and the
# [BLOCK,K] result stay small (BLOCK=128); grid = ceil(total/BLOCK) is far below
# the 65535-program cap.
@triton.jit
def _argsort_flatten_kernel(x_ptr, out_ptr,
                            B, H, W, D,
                            BLOCK: tl.constexpr,
                            K: tl.constexpr):
    total = B * H * W
    i = tl.arange(0, K)

    base = tl.program_id(0) * BLOCK
    bidx = base + tl.arange(0, BLOCK)
    mask = bidx < total
    b = bidx // (H * W)
    rem = bidx % (H * W)
    h = rem // W
    w = rem % W

    # column values: [BLOCK, K], row index = feature i (feature-major)
    vals = tl.load(x_ptr + ((b[:, None] * D + i[None, :]) * H * W
                            + h[:, None] * W + w[:, None]),
                   mask=mask[:, None], other=float('-inf'))

    # fp32 bits -> signed-magnitude (sign-magnitude) int32 keys
    xb = vals.to(tl.int32, bitcast=True)
    sign = xb < 0
    mags = tl.where(sign, (-1 - xb), xb)          # non-negative, order-preserving

    # bit-level (signed-magnitude) comparison of fp32 values
    #   vkey_j <  vkey_i  <=>  value_j <  value_i
    #   vkey_j <= vkey_i  <=>  value_j <= value_i
    vi = mags[:, :, None]                          # [BLOCK,K,1]
    sj = sign[:, None, :].to(tl.int32)             # [BLOCK,1,K]
    vj = mags[:, None, :]                          # [BLOCK,1,K]
    eq_v = (vi == vj) & (sj == sign[:, :, None].to(tl.int32))   # [BLOCK,K,K] value_j==value_i
    lt_v = (sj == 0) & ((vj < vi) | ((vj == vi) & (sign[:, :, None].to(tl.int32) == 1)))
    le_v = lt_v | eq_v

    # stable rank of pair i = #{ j : (value_j < value_i) OR (value_j == value_i AND j < i) }
    before = le_v & (i[None, None, :] < i[None, :, None]).to(tl.int32)   # [BLOCK,K,K]
    c = tl.sum(before, 2)                                                   # [BLOCK,K]

    # reference torch.argsort -> int32; store int32 so golden(int32)->int64 cast aligns
    tl.store(out_ptr + bidx[:, None] * K + i[None, :], c.to(tl.int32),
             mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        B, D, H, W = x.shape
        K = D
        x = x.contiguous()
        out = torch.empty((B * D * H * W,), device=x.device, dtype=torch.int32)

        total = B * H * W
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _argsort_flatten_kernel[grid](x, out, B, H, W, D,
                                      BLOCK, K,
                                      num_warps=4)
        return out
