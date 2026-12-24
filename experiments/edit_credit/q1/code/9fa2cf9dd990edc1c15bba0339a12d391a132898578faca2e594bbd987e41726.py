import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (Model in reference.py):
#     x = torch.argsort(x, dim=self.dim)     # stable ascending argsort along dim
#     x = nn.Flatten()(x)                    # flatten the last two dims
# Shapes: x (B, F, H, W) float32, self.dim = 1, F = 3.
#
# torch.argsort(dim=1, stable=True) over the F=3 axis yields, for each grid
# position p and each feature f, the *rank* of x[b, f, p] among the F values
# x[b, :, p] with a stable tie-break (on equality the smaller feature index
# sorts first).  The flattened output is therefore exactly
#
#     out[b, f, p] = #{f' : x[b, f', p] < x[b, f, p]}
#                  + #{f' : x[b, f', p] == x[b, f, p] and f' < f}
#
# which lies in [0, F-1].  For one fixed p the whole (B, F) column is contiguous
# (offset b*F*HW + f*HW + p), so a single program per p handles every (b, f).
# Every (b, f) lane independently counts, over the F feature slots, how many are
# smaller / equal-with-lower-index.  The only reduction is the scalar sum over
# the F comparison lanes (per-lane comparisons + tl.sum; no in-register shuffle
# or cross-lane scan), and the result is an exact int64 store of the rank.
# ---------------------------------------------------------------------------


@triton.jit
def _argsort_dim1_flatten_kernel(
    X,
    OUT,
    B,
    F,
    HW,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    K: tl.constexpr,
):
    # ROWS = B*F contiguous rows of the (B, F, HW) output.  Each row r decodes
    # to batch b = r // F and feature f = r % F.  The row's HW-th column element
    # (offset r*HW + p) is the rank of x[b, f, p].
    p = tl.program_id(0)
    HW32 = HW.to(tl.int32)
    FHW = F * HW32                 # int32 element stride between consecutive rows
    F32 = F

    r = tl.arange(0, ROWS).to(tl.int32)      # (ROWS,)
    b = r // F32                            # (ROWS,) batch index
    f = r % F32                             # (ROWS,) feature index
    rHW = r * HW32                          # (ROWS,) row base offset

    k = tl.arange(0, K).to(tl.int32)        # (K,) feature-slot lane
    kf = (k < F)                            # (K,)

    # x[b, k, p] for the (ROWS, K) matrix of (row, feature-slot) pairs.
    off_mat = (b[:, None] * FHW) + (k[None, :] * HW32) + p     # (ROWS, K) int32
    mask_mat = kf[None, :]                                    # (1, K)
    xmat = tl.load(X + off_mat, mask=mask_mat, other=0.0)     # (ROWS, K)

    # self value x[b, f, p] for each row lane r.
    self_off = rHW + f * HW32 + p             # (ROWS,) int32
    selfx = tl.load(X + self_off)             # (ROWS,)
    sx = selfx[:, None]                       # (ROWS, 1)

    smaller = (xmat < sx) & kf[None, :]                       # (ROWS, K)
    equal_lo = (xmat == sx) & (k[None, :] < f[:, None]) & kf[None, :]  # (ROWS, K)

    rank = tl.sum(smaller, 1) + tl.sum(equal_lo, 1)           # (ROWS,) int32

    # Store the exact int64 rank at offset r*HW + p for every row.
    tl.store(OUT + rHW + p, rank.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, F, H, W = x.shape
        HW = H * W
        assert self.dim == 1
        # K: smallest power of two >= F (here F = 3 -> K = 4).
        K = 1
        while K < F:
            K *= 2
        out = torch.empty((B, F, HW), device=x.device, dtype=torch.int64)
        ROWS = B * F  # power of two (B=16, F=3 -> 48)
        grid = (HW,)
        _argsort_dim1_flatten_kernel[grid](x, out, B, F, HW, ROWS=ROWS, BLOCK=1, K=K)
        return out


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [1]
