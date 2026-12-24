import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_equal_kernel(a_ptr, b_ptr, g1_ptr, g2_ptr, eq_ptr, res_ptr,
                           M, N,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Single fixed grid of NUM programs. Each program walks a tile of the
    # (M, N) meshgrid and computes, from the raw 1-D inputs a (len M) and
    # b (len N):
    #   grid1[i, j] = a[i]
    #   grid2[i, j] = b[j]
    #   eq[i, j]    = (a[i] == b[j])
    # Program 0 additionally ORs the per-element inequality into res_ptr.
    pid = tl.program_id(0)
    num = tl.num_programs(0)

    tiles_m = tl.cdiv(M, BLOCK_M)
    tiles_n = tl.cdiv(N, BLOCK_N)
    tiles = tiles_m * tiles_n

    # OR-accumulator for "does any element differ?" (program 0 only publishes)
    bad = tl.full((), 0, tl.int32)

    for t in range(pid, tiles, num):
        tm = t // tiles_n
        tn = t % tiles_n

        rm = tm * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = tn * BLOCK_N + tl.arange(0, BLOCK_N)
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

        bad += tl.sum((a2 != b2).to(tl.int32) * m2.to(tl.int32))

    if pid == 0:
        tl.store(res_ptr, bad)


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
        res = torch.empty((), dtype=torch.int32, device=dev)

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (256,)
        _meshgrid_equal_kernel[grid](a, b, grid1, grid2, eq, res, M, N,
                                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        # torch.equal(grid1, grid2) is a scalar bool: True iff nothing differs.
        result = (res == 0).to(torch.bool)

        return grid1, grid2, result
