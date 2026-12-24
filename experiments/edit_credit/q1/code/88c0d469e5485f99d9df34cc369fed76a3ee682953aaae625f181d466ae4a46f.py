import torch
import triton
import triton.language as tl


@triton.jit
def _maxlog2_kernel(X, Out,
                    M, N, C, K,
                    Mstride, Nstride, Cstride, Kstride,
                    BM: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)

    mmask = offs_m < M
    kmask = offs_k < K
    NEG = float('-inf')

    # n (dim=1) is the max-reduction dim; each program handles one n.
    # m (dim=0) is a full reduction dim.  We reduce m in BM-sized chunks:
    #   * masked lanes are fully out-of-range (other=-inf), so an in-range
    #     log2 is never fed a masked lane -> no NaN;
    #   * the chunk tile is small (BM*BK floats), so it fits NPU unified memory.
    # Reference keeps dim=0 (keepdim max over dim=1), so out[m,0,c,k] is the
    # same for every m; we write each chunk's per-(n,c,k) result to all BM
    # m-slices it covers.  Chunks are disjoint, so this is a clean broadcast
    # and the per-(n,c,k) value is invariant to the m-chunking.
    for m0 in tl.range(0, M, BM):
        mrow = m0 + offs_m
        # (BM, BK) tile at fixed (n=pid_n), rows m0..m0+BM
        xaddr = (mrow[:, None] * Mstride
                 + pid_n * Nstride
                 + offs_k[None, :] * Kstride)
        mask = mmask[:, None] & kmask[None, :]
        for c in tl.range(0, C):
            x = tl.load(X + xaddr + c * Cstride, mask=mask, other=NEG)
            x = tl.max(x, axis=0)            # over the BM m-lanes -> (BK,)
            r = tl.log2(x)
            # write r to all BM m-slices covered by this chunk: out[m,0,c,k]
            out_base = c * K + pid_n * (C * K) + offs_k
            for j in tl.range(0, BM):
                tl.store(Out + (m0 + j) * Mstride + out_base, r, mask=kmask)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N, C, K = x.shape
        out = torch.empty((M, 1, C, K), dtype=x.dtype, device=x.device)

        # 2D tile BM*BK floats (16*128=8KB) fits NPU UB; BK divides K so masked
        # lanes are only fully-out-of-range (never log2'd in-range) -> no NaN.
        BM = min(_next_pow2(M), 16)
        BK = min(_next_pow2(K), 128)

        Mstride = N * C * K
        Nstride = C * K
        Cstride = K
        Kstride = 1

        grid = (N, triton.cdiv(K, BK))
        _maxlog2_kernel[grid](x, out, M, N, C, K,
                              Mstride, Nstride, Cstride, Kstride,
                              BM=BM, BK=BK)
        return out
