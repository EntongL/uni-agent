import torch
import triton
import triton.language as tl


@triton.jit
def _arange_multiply_kernel(x_ptr, out_ptr, start, end,
                            dim0, dim1, dim2, dim3,
                            BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # total elements
    total = dim0 * dim1 * dim2 * dim3
    # linear index of this program's tile
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    # arange index is along dim1 (the -1 dim in view(1,-1,1,1))
    # shape is [dim0, dim1, dim2, dim3]; arange_tensor has shape [1, dim1, 1, 1]
    # so the arange value depends only on the dim1 coordinate
    # linear index -> coordinates (row-major):
    # i0 = idx // (dim1*dim2*dim3)
    # rem = idx % (dim1*dim2*dim3)
    # i1 = rem // (dim2*dim3)
    d23 = dim2 * dim3
    i1 = (idx // d23) % dim1
    arange_val = (start + i1).to(x_ptr.dtype.element_ty)
    x = tl.load(x_ptr + idx, mask=mask, other=0.0)
    result = x * arange_val
    tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, start, end, multiplier):
        super().__init__()
        self.start = start
        self.end = end
        self.multiplier = multiplier

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        dim0, dim1, dim2, dim3 = shape[0], shape[1], shape[2], shape[3]
        total = dim0 * dim1 * dim2 * dim3
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _arange_multiply_kernel[grid](
            x, out, self.start, self.end,
            dim0, dim1, dim2, dim3,
            BLOCK=BLOCK,
        )
        return out
