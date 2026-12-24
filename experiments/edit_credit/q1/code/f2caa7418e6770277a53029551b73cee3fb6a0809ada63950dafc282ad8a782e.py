import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_maximum_kernel(
    in1_ptr,
    in2_ptr,
    out_ptr,
    s0: tl.constexpr,
    s1: tl.constexpr,
    s2: tl.constexpr,
    idx1_div: tl.constexpr,
    idx1_mod: tl.constexpr,
    idx2_div: tl.constexpr,
    idx2_mod: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total = s0 * s1 * s2
    for start in range(pid, total, tl.num_programs(0)):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        a = tl.load(in1_ptr + offs, mask=mask, other=0.0)
        b = tl.load(in2_ptr + offs, mask=mask, other=0.0)
        g1 = (offs // idx1_div) % idx1_mod
        g2 = (offs // idx2_div) % idx2_mod
        res = tl.maximum(a + g1.to(a.dtype), b + g2.to(b.dtype))
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1: int, dim2: int):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(input1)
        size = input1.shape
        ndim = len(size)
        # compute strides (row-major contiguous)
        strides = [1] * ndim
        for i in range(ndim - 2, -1, -1):
            strides[i] = strides[i + 1] * size[i + 1]
        # grid index along axis dim1 / dim2
        idx1_div = strides[self.dim1]
        idx1_mod = size[self.dim1]
        idx2_div = strides[self.dim2]
        idx2_mod = size[self.dim2]
        total = input1.numel()
        BLOCK = 128
        grid = (256,)
        _meshgrid_arange_maximum_kernel[grid](
            input1,
            input2,
            out,
            s0=size[0],
            s1=size[1],
            s2=size[2],
            idx1_div=idx1_div,
            idx1_mod=idx1_mod,
            idx2_div=idx2_div,
            idx2_mod=idx2_mod,
            BLOCK=BLOCK,
        )
        return out
