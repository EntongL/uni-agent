import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_equal_kernel(a_ptr, b_ptr, g1_ptr, g2_ptr, eq_ptr,
                           M, N,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Compute meshgrid directly from the 1-D inputs a (len M) and b (len N).
    #   grid1[i, j] = a[i]
    #   grid2[i, j] = b[j]
    #   eq[i, j]    = (a[i] == b[j])
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mm = rm < M
    nn = rn < N

    a = tl.load(a_ptr + rm, mask=mm, other=0.0)          # [BLOCK_M]
    b = tl.load(b_ptr + rn, mask=nn, other=0.0)          # [BLOCK_N]

    a2 = a[:, None]                                      # [BLOCK_M, 1]
    b2 = b[None, :]                                      # [1, BLOCK_N]

    offs = rm[:, None] * N + rn[None, :]
    m2 = mm[:, None] & nn[None, :]

    tl.store(g1_ptr + offs, a2, mask=m2)
    tl.store(g2_ptr + offs, b2, mask=m2)
    tl.store(eq_ptr + offs, a2 == b2, mask=m2)


@triton.jit
def _all_kernel(eq_ptr, total, out_ptr, BLOCK: tl.constexpr):
    # grid-stride reduction: is every element of eq true?
    acc = tl.full((), 1, tl.int32)
    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < total
        v = tl.load(eq_ptr + offs, mask=m, other=1)
        acc = acc * tl.min(v)
    tl.store(out_ptr, acc)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, a, b):
        a = a.contiguous()
        b = b.contiguous()
        M = a.shape[0]
        N = b.shape[0]
        dev = a.device

        grid1 = torch.empty((M, N), dtype=a.dtype, device=dev)
        grid2 = torch.empty((M, N), dtype=b.dtype, device=dev)
        eq = torch.empty(M * N, dtype=torch.int32, device=dev)

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _meshgrid_equal_kernel[grid](a, b, grid1, grid2, eq, M, N,
                                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        # scalar equality: torch.equal(grid1, grid2) == all elements equal
        out = torch.empty((), dtype=torch.int32, device=dev)
        BLOCK = 1024
        _all_kernel[(1,)](eq, M * N, out, BLOCK=BLOCK)
        result = bool(out.item())

        return grid1, grid2, result
