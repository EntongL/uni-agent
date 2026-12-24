import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator: out = ReLU6( F.cosine_similarity(x1, x2, dim=1) )
#   x1, x2 : (N0, K, N2, N3) contiguous ; cosine_similarity default dim=1 -> reduce over K (axis 1)
#   out    : (N0, N2, N3)
# out[b, i, j] = (sum_k x1[b,k,i,j]*x2[b,k,i,j]) / ( sqrt(sum_k x1^2) * sqrt(sum_k x2^2) ), ReLU6-clipped.
#
# The reduction axis is k (axis 1), which is NEITHER the i nor j output axis. So a 2D tile over
# (i, j) accumulates over k with purely elementwise ops (no cross-lane reduce). For fixed (b, k)
# the input sub-tile x1[b, k, i0:i0+BI, j0:j0+BJ] is a contiguous 2D region (row stride N3, col
# stride 1) with j contiguous -> fully coalesced 2D loads.
@triton.jit
def _cosre_lu6_tile_kernel(
    X1, X2, OUT,
    K, N2, N3,
    KPN,            # K * N2 * N3  (stride between b slabs)
    PLANE,          # N2 * N3       (stride between k planes)
    BI: tl.constexpr, BJ: tl.constexpr,
):
    pb = tl.program_id(0)
    pi = tl.program_id(1)
    pj = tl.program_id(2)
    i0 = pi * BI
    j0 = pj * BJ

    ri = i0 + tl.arange(0, BI)          # [BI]
    cj = j0 + tl.arange(0, BJ)          # [BJ]
    mi = ri < N2
    mj = cj < N3
    mask2 = mi[:, None] & mj[None, :]   # [BI, BJ]

    # 2D in-tile coordinate offsets (i major stride N3, j minor stride 1)
    ij = ri[:, None] * N3 + cj[None, :]  # [BI, BJ]
    obase = pb * (N2 * N3)               # out b-slab base (out is (N0,N2,N3) contiguous)

    dot = tl.zeros((BI, BJ), dtype=tl.float32)
    n1 = tl.zeros((BI, BJ), dtype=tl.float32)
    n2 = tl.zeros((BI, BJ), dtype=tl.float32)

    for kk in tl.range(0, K):
        poff = pb * KPN + kk * PLANE + ij
        a = tl.load(X1 + poff, mask=mask2, other=0.0).to(tl.float32)
        c = tl.load(X2 + poff, mask=mask2, other=0.0).to(tl.float32)
        dot += a * c
        n1 += a * a
        n2 += c * c

    denom = tl.sqrt(n1) * tl.sqrt(n2)
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = dot / denom
    sim = tl.minimum(tl.maximum(sim, 0.0), 6.0)   # ReLU6 via intrinsics (not python max/min)

    ooff = obase + ij
    tl.store(OUT + ooff, sim.to(OUT.dtype.element_ty), mask=mask2)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        N0, K, N2, N3 = x1.shape
        out = torch.empty((N0, N2, N3), device=x1.device, dtype=x1.dtype)

        BI = 4
        BJ = 64
        KPN = K * N2 * N3
        PLANE = N2 * N3
        grid = (N0, triton.cdiv(N2, BI), triton.cdiv(N3, BJ))

        _cosre_lu6_tile_kernel[grid](
            x1, x2, out,
            K, N2, N3,
            KPN, PLANE,
            BI=BI, BJ=BJ,
        )
        return out
