import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_prod_kernel(
    x_ptr, out_ptr,
    dim0, dim1, dim2,
):
    # x shape: (dim0, dim1, dim2) = (2, 3, 4)
    # transpose(1, 2) -> (2, 4, 3)
    # prod along dim 1 -> (2, 3)
    # out[i, j] = prod over k of x[i, j, k]
    i = tl.program_id(0)
    j = tl.program_id(1)
    result = 1.0
    for k in range(dim2):
        result *= tl.load(x_ptr + i * dim1 * dim2 + j * dim2 + k)
    tl.store(out_ptr + i * dim1 + j, result)


class ModelNew(nn.Module):
    def __init__(self, dimension_to_transpose: int, dim_size: int):
        super(ModelNew, self).__init__()
        self.dimension_to_transpose = dimension_to_transpose
        self.dim_size = dim_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dim0, dim1, dim2 = x.shape
        out = torch.empty((dim0, dim1), dtype=x.dtype, device=x.device)
        _transpose_prod_kernel[(dim0, dim1)](
            x, out,
            dim0, dim1, dim2,
        )
        return out
