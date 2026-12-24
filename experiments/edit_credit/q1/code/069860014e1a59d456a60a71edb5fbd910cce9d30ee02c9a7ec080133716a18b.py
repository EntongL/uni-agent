import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_max_kernel(
    in1_ptr,
    in2_ptr,
    out_ptr,
    size0,
    size1,
    size2,
    dim1,
    dim2,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = size0 * size1 * size2

    for start in range(pid * BLOCK, total, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total

        # Decompose flat index into (i0, i1, i2)
        i2 = offs % size2
        tmp = offs // size2
        i1 = tmp % size1
        i0 = tmp // size1

        # Gather the two coordinate dimensions selected by dim1/dim2
        c1 = tl.where(dim1 == 0, i0, tl.where(dim1 == 1, i1, i2))
        c2 = tl.where(dim2 == 0, i0, tl.where(dim2 == 1, i1, i2))

        v1 = tl.load(in1_ptr + offs, mask=mask)
        v2 = tl.load(in2_ptr + offs, mask=mask)

        # grid1 = arange(size(dim1)) broadcast over dim2 axis
        # grid2 = arange(size(dim2)) broadcast over dim1 axis
        g1 = c1.to(v1.dtype)
        g2 = c2.to(v1.dtype)

        res = tl.maximum(v1 + g1, v2 + g2)
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1: int, dim2: int):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
        shape = input1.shape
        ndim = input1.dim()
        size0 = shape[0] if ndim > 0 else 1
        size1 = shape[1] if ndim > 1 else 1
        size2 = shape[2] if ndim > 2 else 1
        total = size0 * size1 * size2

        out = torch.empty_like(input1)
        BLOCK = 1024
        grid = (256,)
        _meshgrid_max_kernel[grid](
            input1,
            input2,
            out,
            size0,
            size1,
            size2,
            self.dim1,
            self.dim2,
            BLOCK=BLOCK,
        )
        return out
