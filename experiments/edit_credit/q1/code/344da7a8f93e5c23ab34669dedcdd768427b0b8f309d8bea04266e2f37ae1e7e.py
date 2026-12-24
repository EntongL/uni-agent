import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_kernel(X, Out, M, N,
                       BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < N

    # cumsum along dim 0 (rows). Process row-tiles with a running carry so the
    # inclusive scan stays correct across tile boundaries.
    carry = tl.zeros((BN,), dtype=X.dtype.element_ty)
    for r0 in range(0, M, BM):
        offs_m = r0 + tl.arange(0, BM)
        mask2d = (offs_m[:, None] < M) & (mask_n[None, :])
        ptr = X + offs_m[:, None] * N + offs_n[None, :]
        tile = tl.load(ptr, mask=mask2d, other=0.0)
        c = tl.cos(tile)
        cs = tl.cumsum(c, axis=0)          # inclusive scan within the tile
        out_tile = cs + carry[None, :]
        optr = Out + offs_m[:, None] * N + offs_n[None, :]
        tl.store(optr, out_tile, mask=mask2d)
        carry = carry + tl.sum(c, axis=0)  # accumulate tile total into carry


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)
        BN = triton.next_power_of_2(N)
        BM = triton.next_power_of_2(M)
        grid = (triton.cdiv(N, BN),)
        _cos_cumsum_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
