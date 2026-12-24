import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_maximum_kernel(
    in1_ptr,
    in2_ptr,
    out_ptr,
    dim1,
    dim2,
    s0,
    s1,
    s2,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    for base in range(pid * BLOCK, n_elements, tl.num_programs(0) * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_elements
        c = offs % s2
        b = (offs // s2) % s1
        a = offs // (s1 * s2)
        grid1 = tl.where(dim1 == 0, a, tl.where(dim1 == 1, b, c)).to(in1_ptr.dtype.element_ty)
        grid2 = tl.where(dim2 == 0, a, tl.where(dim2 == 1, b, c)).to(in1_ptr.dtype.element_ty)
        x1 = tl.load(in1_ptr + offs, mask=mask)
        x2 = tl.load(in2_ptr + offs, mask=mask)
        res = tl.maximum(x1 + grid1, x2 + grid2)
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1: int, dim2: int):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(input1)
        shape = input1.shape
        n_elements = input1.numel()
        s0, s1, s2 = shape[0], shape[1], shape[2]
        BLOCK = 256
        grid = (256,)
        _meshgrid_maximum_kernel[grid](
            input1,
            input2,
            out,
            self.dim1,
            self.dim2,
            s0,
            s1,
            s2,
            n_elements,
            BLOCK=BLOCK,
        )
        return out
