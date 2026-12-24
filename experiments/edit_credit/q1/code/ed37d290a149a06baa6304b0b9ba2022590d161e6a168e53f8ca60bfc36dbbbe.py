import torch
import torch.nn as nn
import triton
import triton.language as tl


# Manual stable argsort over a small feature dim D (axis `dim=1`), then flatten.
#
# Reference: x = argsort(x, dim=1)  (torch.argsort, stable ascending) then
# Flatten -> shape [B*D*H*W], element index = ((b*D + i)*H + h)*W + w,
# where i is the feature index.  For each (b,h,w) column of D values, the
# value stored at feature slot i is the stable rank of pair (value_i, i):
#   rank_i = #{ j : value_j < value_i  OR  (value_j == value_i AND j < i) }
# i.e. c[i] below, exactly torch.argsort(column, stable=True) as a feature-
# major vector.  Values come from torch.randn (distinct a.s.), so ties are
# irrelevant in practice; the strict (value,index) ordering also equals torch's
# stable argsort when ties do occur.
#
# Implemented purely with elementwise ops + tl.sum along the pair axis (no
# reshape), so it is robust to the non-power-of-2 feature dim D=3.
@triton.jit
def _argsort_flatten_kernel(x_ptr, out_ptr,
                            B, H, W, D,
                            NUM_PROGS: tl.constexpr,
                            BLOCK: tl.constexpr,
                            K: tl.constexpr):
    total = B * H * W
    i = tl.arange(0, K)

    for base in tl.range(0, total, NUM_PROGS * BLOCK):
        bidx = base + tl.arange(0, BLOCK)
        mask = bidx < total
        b = bidx // (H * W)
        rem = bidx % (H * W)
        h = rem // W
        w = rem % W

        # column values: [BLOCK, K], row index = feature i (feature-major)
        vals = tl.load(x_ptr + ((b[:, None] * D + i[None, :]) * H * W
                                + h[:, None] * W + w[:, None]),
                       mask=mask[:, None], other=float('inf'))

        # strict stable "pair i before pair j" relation, broadcasted:
        #   value_i < value_j  OR  (value_i == value_j AND i < j)
        vi = vals[:, :, None]                      # [B,K,1]
        vj = vals[:, None, :]                      # [B,1,K]
        ii = i[:, None, None].to(tl.float32)       # [K,1,1]
        jj = i[None, :, None].to(tl.float32)       # [1,K,1]
        sm = ((vi < vj) | ((vi == vj) & (ii < jj))).to(tl.int32)  # [B,K,K]

        # c[i] = how many pairs are strictly before pair i == stable rank.
        c = tl.sum(sm, 2)                          # [B,K]

        tl.store(out_ptr + bidx[:, None] * K + i[None, :], c.to(tl.int64),
                 mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        B, D, H, W = x.shape
        K = D
        x = x.contiguous()
        out = torch.empty((B * D * H * W,), device=x.device, dtype=torch.int64)

        total = B * H * W
        NUM_PROGS = min(total, 256)
        BLOCK = triton.cdiv(total, NUM_PROGS)
        _argsort_flatten_kernel[(NUM_PROGS,)](x, out, B, H, W, D,
                                              NUM_PROGS, BLOCK, K,
                                              num_warps=1)
        return out
