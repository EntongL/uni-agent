import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_kernel(
    in1_ptr, in2_ptr, out_ptr,
    dim1, dim2,
    size0, size1, size2,
    numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, numel, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        # decompose linear index into (b, c, r) = (i0, i1, i2)
        r = idx % size2
        t = idx // size2
        c = t % size1
        b = t // size1
        grid1 = tl.where(dim1 == 0, b, tl.where(dim1 == 1, c, r)).to(in1_ptr.dtype.element_ty)
        grid2 = tl.where(dim2 == 0, b, tl.where(dim2 == 1, c, r)).to(in1_ptr.dtype.element_ty)
        a = tl.load(in1_ptr + idx, mask=mask) + grid1
        b2 = tl.load(in2_ptr + idx, mask=mask) + grid2
        res = tl.maximum(a, b2)
        tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1: int, dim2: int):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(input1)
        shape = input1.shape
        size0, size1, size2 = shape[0], shape[1], shape[2]
        numel = input1.numel()
        BLOCK = 1024
        grid = (256,)
        _maximum_kernel[grid](
            input1, input2, out,
            self.dim1, self.dim2,
            size0, size1, size2,
            numel,
            BLOCK=BLOCK,
        )
        return out
