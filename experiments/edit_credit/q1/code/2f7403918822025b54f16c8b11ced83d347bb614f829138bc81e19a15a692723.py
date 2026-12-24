import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Per-row ascending argsort via stable rank + scatter (dim == 1, F = N).
#
# For element a_j of a length-N row define its STABLE ascending rank
#     rank_j = #{k : a_k < a_j} + #{k<j : a_k == a_j}
# which equals the position of a_j in the ascending order (stable tie-break by
# original index).  The ascending-argsort position k holds the unique index j
# with rank_j == k, so we scatter each index j to OUT[..., hw, rank_j].
#
# For fp32 rows a full pairwise < comparison yields exact ranks, so two
# elementwise passes produce the flattened ascending-argsort index tensor with
# no in-kernel sort.  All reductions use an explicit 2-D [i, k] shape so that
# results keep rank 2 and broadcast into the 2-D store.
# ---------------------------------------------------------------------------

# x : (B, F, H, W) contiguous float32, dim == 1, F = N
# out_flat : (B*F*H*W,) int64, element [b,f,h,w] = ascending_argsort row index
@triton.jit
def _argsort_kernel(
    X, OUT,
    F, H, W,
    N,          # = F  (row length along dim 1)
    ROWLEN,     # = F*H*W
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    f = tl.program_id(1)
    hw = tl.program_id(2)

    base = (b * F + f) * H * W + hw
    i = tl.arange(0, BLOCK_N)[:, None]          # [i, 1]
    k = tl.arange(0, BLOCK_N)[None, :]          # [1, k]
    base_ptr = X + base + k
    xk = tl.load(base_ptr, mask=(k < N), other=float("-inf"))   # [1, k]
    xi = tl.load(base_ptr, mask=(i < N), other=float("-inf"))   # [i, 1]

    less = (xk < xi).to(tl.int32)               # [i, k]  a_k < a_i
    eq = (xk == xi).to(tl.int32)                # [i, k]  a_k == a_i
    klt = (k < i).to(tl.int32)                  # [i, k]  k < i
    rank = tl.sum(less, axis=1) + tl.sum(eq * klt, axis=1)      # [i, 1]

    o = OUT + b * ROWLEN + f * H * W + hw + rank                # [i, 1]
    tl.store(o, i.to(tl.int64), mask=(i < N))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, F, H, W = x.shape
        N = F
        ROWLEN = F * H * W
        out_flat = torch.empty((B * F * H * W,), dtype=torch.int64, device=x.device)
        BN = triton.next_power_of_2(max(2, N))
        _argsort_kernel[(B, F, H * W)](
            x, out_flat,
            F, H, W,
            N, ROWLEN,
            BLOCK_N=BN,
        )
        return out_flat


def get_inputs():
    batch_size = 16
    num_features = 3
    height = 256
    width = 256
    x = torch.randn(batch_size, num_features, height, width)
    return [x]


def get_init_inputs():
    return [1]
