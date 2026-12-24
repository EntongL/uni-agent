import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Per-row ascending argsort via stable rank + scatter (dim == 1, F = N).
#
# For element a_i of a length-N row, its STABLE ascending rank is
#     rank_i = #{k : a_k < a_i} + #{k<i : a_k == a_i}
# i.e. the position of a_i in the ascending order (stable tie-break by index).
# The ascending-argsort position r holds the unique index i with rank_i == r,
# so each index i is scattered to OUT[..., hw, rank_i].
#
# fp32 rows => full pairwise < comparison gives exact ranks; two elementwise
# passes produce the flattened ascending-argsort index tensor, no in-kernel
# sort.  All [i,k] operands are built from tl.broadcast_to(arange,[BN,BN]) and
# reduced with an explicit [BN,BN] mask (avoids the [i,1]/[1,k] broadcast form
# that the sandbox compiler rejects).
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
    x = tl.load(X + base + tl.arange(0, BLOCK_N),
                mask=(tl.arange(0, BLOCK_N) < N), other=float("-inf"))   # [N]

    i2 = tl.broadcast_to(tl.arange(0, BLOCK_N)[:, None], (BLOCK_N, BLOCK_N))
    k2 = tl.broadcast_to(tl.arange(0, BLOCK_N)[None, :], (BLOCK_N, BLOCK_N))
    xk2 = tl.broadcast_to(x[None, :], (BLOCK_N, BLOCK_N))
    xi2 = tl.broadcast_to(x[:, None], (BLOCK_N, BLOCK_N))

    valid = (k2 < N)
    lt2 = tl.where(valid, (xk2 < xi2).to(tl.int32), 0)
    eq2 = tl.where(valid, (xk2 == xi2).to(tl.int32), 0)
    klt2 = (k2 < i2).to(tl.int32)

    lt = tl.sum(lt2, axis=1)
    le = tl.sum(eq2 * klt2, axis=1)
    rank = lt + le                                                    # [N]

    off = tl.arange(0, BLOCK_N)
    o = OUT + b * ROWLEN + f * H * W + hw + rank
    tl.store(o, off.to(tl.int64), mask=(off < N))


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
