import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_equal_kernel(a_ptr, b_ptr, g1_ptr, g2_ptr, eq_ptr,
                           N,
                           BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(g1_ptr + offs, a, mask=mask)
    tl.store(g2_ptr + offs, b, mask=mask)
    tl.store(eq_ptr + offs, a == b, mask=mask)


@triton.jit
def _all_kernel(eq_ptr, N, out_ptr, BLOCK: tl.constexpr):
    # grid-stride reduction: is every element of eq true?
    acc = tl.full((), 1, tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < N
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
        dim1 = a.shape[0]
        dim2 = b.shape[0]
        dev = a.device

        grid1 = torch.empty((dim1, dim2), dtype=a.dtype, device=dev)
        grid2 = torch.empty((dim1, dim2), dtype=b.dtype, device=dev)

        # row-expand a: out[i, j] = a[i]
        a2 = a.view(-1, 1).expand(dim1, dim2).contiguous()
        # col-expand b: out[i, j] = b[j]
        b2 = b.view(1, -1).expand(dim1, dim2).contiguous()

        N = dim1 * dim2
        eq = torch.empty(N, dtype=torch.int32, device=dev)

        BLOCK_N = 1024
        grid = (triton.cdiv(N, BLOCK_N),)
        _meshgrid_equal_kernel[grid](a2, b2, grid1, grid2, eq, N,
                                     BLOCK_N=BLOCK_N)

        # scalar equality: torch.equal(grid1, grid2) == all elements equal
        out = torch.empty((), dtype=torch.int32, device=dev)
        BLOCK = 1024
        _all_kernel[(1,)](eq, N, out, BLOCK=BLOCK)
        result = bool(out.item())

        return grid1, grid2, result
