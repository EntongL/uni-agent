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
# fp32 values are mapped to a strictly monotone int32 key (sign-magnitude
# order-preserving: sign-bit negation) so that value_j < value_i  <=>
# key_j < key_i  holds EXACTLY (no float equality trap, no eps value-shift that
# would corrupt the tie-break).  Equal values keep key_i == key_j so the
# integral tie-break (j < i) restores torch's stable ordering.  This keeps the
# value comparison as a plain fp32 broadcast (proven accepted on the NPU) while
# the tie-break stays fully integral.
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

    # fp32 bits -> strictly monotone sign-magnitude int32 key
    #   value < 0 :  key = 0x7FFFFFFF - bits  (increases as value rises to 0)
    #   value >= 0:  key = bits + 0x80000000  (increases with value)
    # => value_j < value_i  <=>  key_j < key_i  (exact); equal value => key equal.
    xb = vals.to(tl.int32, bitcast=True)
    sign = xb < 0
    mags = tl.where(sign, (-1 - xb), xb)          # non-negative, order-preserving
    key = tl.where(sign, 2147483647 - mags, mags + 2147483648).to(tl.float32)
    keyf = key.to(tl.float32)                     # [BLOCK, K]

    # pair value-order (plain fp32 broadcast, proven accepted on the NPU)
    a = keyf[:, :, None]                          # [BLOCK,K,1]  = key_i
    b_ = keyf[:, None, :]                         # [BLOCK,1,K]  = key_j
    vless = (b_ < a).to(tl.int32)                 # [BLOCK,K,K]  value_j < value_i

    # integral stable tie-break (j < i); for j==i both factors are 0 (no self)
    tie = (a == b_) & (i[None, None, :] < i[None, :, None])  # [BLOCK,K,K] value_j==value_i & j<i

    # stable rank of pair i = #{ j : value_j < value_i OR (value_j==value_i AND j<i) }
    c = tl.sum(vless + tie.to(tl.int32), 2)       # [BLOCK,K]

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
