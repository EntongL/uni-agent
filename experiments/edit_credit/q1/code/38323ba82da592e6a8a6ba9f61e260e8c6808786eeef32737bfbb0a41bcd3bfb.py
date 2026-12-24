import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_maximum_kernel(
    in1_ptr,
    in2_ptr,
    out_ptr,
    dim1: tl.constexpr,
    dim2: tl.constexpr,
    n1: tl.constexpr,
    n2: tl.constexpr,
    n3: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    for start in range(pid, n1 * n2 * n3, tl.num_programs(0)):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n1 * n2 * n3
        a = tl.load(in1_ptr + offs, mask=mask, other=0.0)
        b = tl.load(in2_ptr + offs, mask=mask, other=0.0)
        idx2 = offs % n3
        idx1 = (offs // n3) % n2
        res = tl.maximum(a + idx1.to(a.dtype), b + idx2.to(b.dtype))
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1: int, dim2: int):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(input1)
        size = input1.shape
        d1 = size[self.dim1]
        d2 = size[self.dim2]
        total = input1.numel()
        BLOCK = 128
        grid = (256,)
        _meshgrid_arange_maximum_kernel[grid](
            input1,
            input2,
            out,
            dim1=self.dim1,
            dim2=self.dim2,
            n1=d1,
            n2=d2,
            n3=size[-1],
            BLOCK=BLOCK,
        )
        return out
