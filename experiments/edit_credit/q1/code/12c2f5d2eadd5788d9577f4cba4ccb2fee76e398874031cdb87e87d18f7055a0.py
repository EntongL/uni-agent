import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_maximum_kernel(
    in1_ptr,
    in2_ptr,
    out_ptr,
    total,
    idx1_div: tl.constexpr,
    idx1_mod: tl.constexpr,
    idx2_div: tl.constexpr,
    idx2_mod: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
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
        total = input1.numel()
        # row-major strides computed in pure python (no torch op, no loop)
        ndim = len(size)
        if ndim == 1:
            strides = (1,)
        elif ndim == 2:
            strides = (size[1], 1)
        elif ndim == 3:
            strides = (size[1] * size[2], size[2], 1)
        elif ndim == 4:
            strides = (size[1] * size[2] * size[3], size[2] * size[3], size[3], 1)
        else:
            strides = tuple(size[i] * (total // (size[i] * 1)) for i in range(ndim))
        idx1_div = strides[self.dim1]
        idx1_mod = size[self.dim1]
        idx2_div = strides[self.dim2]
        idx2_mod = size[self.dim2]
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _meshgrid_arange_maximum_kernel[grid](
            input1,
            input2,
            out,
            total,
            idx1_div=idx1_div,
            idx1_mod=idx1_mod,
            idx2_div=idx2_div,
            idx2_mod=idx2_mod,
            BLOCK=BLOCK,
        )
        return out
