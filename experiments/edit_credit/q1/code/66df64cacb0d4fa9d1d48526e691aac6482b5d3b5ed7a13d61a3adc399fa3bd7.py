import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(
    x_ptr, y_ptr,
    M, N, P,
    s0, s1,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """out[i,j,k] = x[(i-s0)%M, (j-s1)%N, k]  (roll along dims 0,1)"""
    pid = tl.program_id(0)
    m0 = pid * BLOCK_M
    n0 = (pid % N) * BLOCK_N

    m = m0 + tl.arange(0, BLOCK_M)
    n = n0 + tl.arange(0, BLOCK_N)

    ms = (m - s0) % M
    ns = (n - s1) % N

    # row offset into the contiguous 3D buffer
    base = (ms[:, None] * N + ns[None, :]) * P
    # each program copies its own (m,n) column of P elements
    offs = base + tl.arange(0, P)
    vals = tl.load(x_ptr + offs)
    tl.store(y_ptr + offs, vals)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        M, N, P = x.shape
        s0 = self.shift[0]
        s1 = self.shift[1]
        y = torch.empty_like(x)
        BM = 4
        BN = 4
        grid = (M * N // (BM * BN),)
        _roll3d_kernel[grid](
            x, y,
            M, N, P,
            s0, s1,
            BLOCK_M=BM, BLOCK_N=BN,
        )
        return y
