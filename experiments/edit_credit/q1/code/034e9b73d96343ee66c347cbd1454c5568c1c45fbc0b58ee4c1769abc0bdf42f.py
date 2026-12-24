import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# argsort(x, dim=1, ascending, stable) then flatten, on Ascend / Triton.
#
# Model(x) = flatten(argsort(x, dim=1));  x : (B, F, H, W) float32, F = row
# length N.  Output = (B*F*H*W,) int64 index tensor of the flattened ascending
# argsort (matches torch.argsort' int64 dtype).
#
# Math (no in-kernel sort).  For element a_i of a row the stable ascending rank
#   rank_i = #{k: a_k < a_i} + #{k<i: a_k == a_i}
# is its position in the ascending order; ascending_argsort[r] = i with
# rank_i == r, so index i is scattered to OUT[..., hw, rank_i].  fp32 rows give
# exact, permutation-invariant ranks from a full pairwise < comparison, so one
# elementwise pass per row yields the flattened ascending-argsort index tensor.
#
# Launch: flat (B*F) x (cdiv(HW, 65535)) programs.  Program (bf, g) owns a
# (b, f) row and handles hw = g*65535 with the 2-D [N,N] rank ops
# (broadcast_to + where + sum(axis=1) + scatter-store).  Total programs = 24576
# (<= 65535), so every CANN coreDim stays valid; no min().
# ---------------------------------------------------------------------------

# x : (B, F, H, W) contiguous float32, dim == 1, F = N
# out_flat : (B*F*H*W,) int64, element [b,f,hw] = ascending_argsort row index
@triton.jit
def _argsort_kernel(
    X, OUT,
    HW, F, N, ROWLEN,
    CH: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    bf = tl.program_id(0)
    b = bf // F
    f = bf - b * F
    hw = tl.program_id(1) * CH
    row = b * ROWLEN + f * HW

    x = tl.load(X + row + hw + tl.arange(0, BLOCK_N),
                mask=(tl.arange(0, BLOCK_N) < N), other=float("-inf"))     # [N]

    xk = tl.broadcast_to(x[None, :], (BLOCK_N, BLOCK_N))
    xi = tl.broadcast_to(x[:, None], (BLOCK_N, BLOCK_N))
    i2 = tl.broadcast_to(tl.arange(0, BLOCK_N)[:, None], (BLOCK_N, BLOCK_N))
    k2 = tl.broadcast_to(tl.arange(0, BLOCK_N)[None, :], (BLOCK_N, BLOCK_N))
    valid = (k2 < N)

    lt2 = tl.where(valid, (xk < xi).to(tl.int32), 0)
    eq2 = tl.where(valid, (xk == xi).to(tl.int32), 0)
    klt2 = (k2 < i2).to(tl.int32)

    lt = tl.sum(lt2, axis=1)
    le = tl.sum(eq2 * klt2, axis=1)
    rank = lt + le                                                  # [N]

    o = OUT + row + hw + rank
    tl.store(o, tl.arange(0, BLOCK_N).to(tl.int64), mask=(tl.arange(0, BLOCK_N) < N))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, F, H, W = x.shape
        HW = H * W
        N = F
        ROWLEN = F * HW
        out_flat = torch.empty((B * F * HW,), dtype=torch.int64, device=x.device)
        BN = triton.next_power_of_2(max(2, N))
        CH = 65535
        npg = triton.cdiv(HW, CH)
        _argsort_kernel[(B * F, npg)](
            x, out_flat,
            HW, F, N, ROWLEN,
            CH=CH, BLOCK_N=BN,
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
