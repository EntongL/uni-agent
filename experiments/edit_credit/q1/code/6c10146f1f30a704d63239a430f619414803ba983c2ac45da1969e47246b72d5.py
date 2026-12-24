import torch
import triton
import triton.language as tl


# Reference: build meshgrid of arange(size[dim1]) x arange(size[dim2]) over the
# last two dims (indexing="ij"), then out = max(input1 + grid1, input2 + grid2).
# grid1 broadcasts the dim1 index across the last axis; grid2 broadcasts the dim2
# index across the dim1 axis. We compute this elementwise in a Triton kernel.
@triton.jit
def _meshgrid_maximum_kernel(
    a_ptr, b_ptr, out_ptr,
    n, s0, s1, s2,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, n, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        # Flatten the last two dims into a (s1 x s2) tile, with the leading
        # dim0 index recovered from the integer quotient.
        d0 = offs // (s1 * s2)
        rem = offs % (s1 * s2)
        i = rem // s2  # dim1 index
        j = rem % s2   # dim2 index
        a = tl.load(a_ptr + offs, mask=mask)
        b = tl.load(b_ptr + offs, mask=mask)
        out = tl.maximum(a + i, b + j)
        tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1: int, dim2: int):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(input1)
        shape = input1.shape
        n = input1.numel()
        # Last two dims carry the meshgrid; the leading product is dim0.
        s2 = shape[-1]
        s1 = shape[-2]
        s0 = n // (s1 * s2)
        BLOCK = 1024
        grid = (256,)
        _meshgrid_maximum_kernel[grid](
            input1, input2, out,
            n, s0, s1, s2,
            BLOCK=BLOCK,
        )
        return out
