import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator: out = ReLU6( F.cosine_similarity(x1, x2, dim=1) )
#   x1, x2 : (N0, K, N2, N3) contiguous ; cosine_similarity default dim=1 -> reduce over K
#   out    : (N0, N2, N3)
# For out[b, i, j] = dot_k(x1[b,k,i,j]*x2[b,k,i,j]) / (|x1_col|*|x2_col|), relu6-clipped.
#
# Coalescing: for fixed (b, i) the slice over j is contiguous in memory for every k,
# so each program owns a contiguous j-block of one (b, i) row and loops k with 1D loads.
@triton.jit
def _cosre_lu6_row_kernel(
    X1, X2, OUT,
    K, N2, N3,
    KPN,            # K * N2 * N3  (stride between b slabs)
    PLANE,          # N2 * N3       (stride between k planes)
    BLOCK_J: tl.constexpr,
):
    pb = tl.program_id(0)   # b
    pi = tl.program_id(1)   # i
    pj = tl.program_id(2)   # j tile index
    j0 = pj * BLOCK_J
    offs_j = j0 + tl.arange(0, BLOCK_J)
    mask_j = offs_j < N3

    # base offset (b, k=0, i, j) : pb*KPN + pi*N3 + offs_j ; add k*PLANE per plane
    bbase1 = pb * KPN + pi * N3
    bbase2 = pb * KPN + pi * N3

    acc_dot = tl.zeros((BLOCK_J,), dtype=tl.float32)
    acc_n1 = tl.zeros((BLOCK_J,), dtype=tl.float32)
    acc_n2 = tl.zeros((BLOCK_J,), dtype=tl.float32)

    for kk in tl.range(0, K):
        off1 = bbase1 + kk * PLANE + offs_j
        off2 = bbase2 + kk * PLANE + offs_j
        a = tl.load(X1 + off1, mask=mask_j, other=0.0).to(tl.float32)
        c = tl.load(X2 + off2, mask=mask_j, other=0.0).to(tl.float32)
        acc_dot += a * c
        acc_n1 += a * a
        acc_n2 += c * c

    denom = tl.sqrt(acc_n1) * tl.sqrt(acc_n2)
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = acc_dot / denom
    # ReLU6 via intrinsics (not python max/min)
    sim = tl.minimum(tl.maximum(sim, 0.0), 6.0)

    out_off = pb * (N2 * N3) + pi * N3 + offs_j
    tl.store(OUT + out_off, sim.to(OUT.dtype.element_ty), mask=mask_j)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        N0, K, N2, N3 = x1.shape
        out = torch.empty((N0, N2, N3), device=x1.device, dtype=x1.dtype)

        BLOCK_J = 32
        KPN = K * N2 * N3
        PLANE = N2 * N3
        jtiles = triton.cdiv(N3, BLOCK_J)
        grid = (N0, N2, jtiles)

        _cosre_lu6_row_kernel[grid](
            x1, x2, out,
            K, N2, N3,
            KPN, PLANE,
            BLOCK_J=BLOCK_J,
        )
        return out
