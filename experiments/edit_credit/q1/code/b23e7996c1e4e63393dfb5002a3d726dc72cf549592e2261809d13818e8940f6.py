import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Per-row ascending argsort via rank + scatter (dim == 1, F = N <= 256).
#
# For every element a_j (j in 0..N-1) of a length-N row, define
#     rank_j = #{k : a_k < a_j} + #{k<j : a_k == a_j}
# the stable position of a_j in the ascending order of the row.  Then the
# ascending argsort position k holds index j with rank_j == k, so we can write
# out the flattened ascending-argsort index tensor directly with two
# elementwise passes and no in-kernel sort.  For fp32 rows a full pairwise
# < comparison yields exact, stable ascending ranks.
# ---------------------------------------------------------------------------

# x : (B, F, H, W) contiguous float32, dim == 1, F = N
# out_flat : (B*F*H*W,) int32, element [b,f,h,w] = ascending_argsort row index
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
    a = X + base + tl.arange(0, BLOCK_N)[:, None]
    a_mask = tl.arange(0, BLOCK_N)[:, None] < N

    x_i = tl.load(a, mask=a_mask, other=float("-inf"))

    # stable ascending rank of element i: count(k: x_k < x_i) + count(k<i: x_k == x_i)
    lt = tl.sum((x_i[None, :] < x_i[:, None]).to(tl.int32), axis=1)
    eq = (x_i[None, :] == x_i[:, None]).to(tl.int32)
    lt2 = tl.arange(0, BLOCK_N)[None, :] < tl.arange(0, BLOCK_N)[:, None]
    le = tl.sum((eq * lt2.to(tl.int32)).to(tl.int32), axis=1)
    rank = lt + le

    o = OUT + b * ROWLEN + f * H * W + hw + rank
    tl.store(o, tl.arange(0, BLOCK_N).to(tl.int32), mask=(tl.arange(0, BLOCK_N) < N))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, F, H, W = x.shape
        N = F
        ROWLEN = F * H * W
        out_flat = torch.empty((B * F * H * W,), dtype=torch.int32, device=x.device)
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
