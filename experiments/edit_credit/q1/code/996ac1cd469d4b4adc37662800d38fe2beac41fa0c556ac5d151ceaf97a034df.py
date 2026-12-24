import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_kernel(
    in1_ptr,
    in2_ptr,
    out_ptr,
    n_elements,
    size_dim1,
    size_dim2,
    dim1,
    dim2,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles a block of elements.
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements

    # Convert flat index -> per-dimension indices.
    # Assume 3D tensor of shape (D0, D1, D2) matching the reference.
    idx = tl.where(mask, offsets, 0)
    d0 = idx // (size_dim1 * size_dim2)
    rem = idx % (size_dim1 * size_dim2)
    d1 = rem // size_dim2
    d2 = rem % size_dim2

    # Meshgrid index for dim1 and dim2 positions.
    grid1 = tl.where(dim1 == 0, d0, tl.where(dim1 == 1, d1, d2)).to(in1_ptr.dtype.element_ty)
    grid2 = tl.where(dim2 == 0, d0, tl.where(dim2 == 1, d1, d2)).to(in1_ptr.dtype.element_ty)

    a = tl.load(in1_ptr + offsets, mask=mask)
    b = tl.load(in2_ptr + offsets, mask=mask)

    result = tl.maximum(a + grid1, b + grid2)

    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1: int, dim2: int):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(input1)
        shape = input1.shape
        n_elements = input1.numel()
        size_dim1 = shape[self.dim1]
        size_dim2 = shape[self.dim2]

        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)

        _maximum_kernel[grid](
            input1,
            input2,
            out,
            n_elements,
            size_dim1,
            size_dim2,
            self.dim1,
            self.dim2,
            BLOCK=BLOCK,
        )
        return out
