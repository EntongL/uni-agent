import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_kernel(
    x_ptr, indices_ptr, out_ptr,
    x_stride0, x_stride1, x_stride2,
    out_stride0, out_stride1, out_stride2,
    dim0, dim1, dim2,
    num_indices,
    dim,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0)
    if idx >= num_indices:
        return
    sel = tl.load(indices_ptr + idx)

    if dim == 0:
        # output shape: (num_indices, dim1, dim2)
        for j in range(0, dim1):
            for k in range(0, dim2):
                val = tl.load(x_ptr + sel * x_stride0 + j * x_stride1 + k * x_stride2)
                tl.store(out_ptr + idx * out_stride0 + j * out_stride1 + k * out_stride2, val)
    elif dim == 1:
        # output shape: (dim0, num_indices, dim2)
        for i in range(0, dim0):
            for k in range(0, dim2):
                val = tl.load(x_ptr + i * x_stride0 + sel * x_stride1 + k * x_stride2)
                tl.store(out_ptr + i * out_stride0 + idx * out_stride1 + k * out_stride2, val)
    else:
        # output shape: (dim0, dim1, num_indices)
        for i in range(0, dim0):
            for j in range(0, dim1):
                val = tl.load(x_ptr + i * x_stride0 + j * x_stride1 + sel * x_stride2)
                tl.store(out_ptr + i * out_stride0 + j * out_stride1 + idx * out_stride2, val)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension: int, indices_shape: tuple):
        super(ModelNew, self).__init__()
        self.dimension = dimension
        self.indices_shape = indices_shape

    def forward(self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        indices = indices.contiguous()
        dim = self.dimension
        shape = list(x.shape)
        num_indices = indices.shape[0]

        out_shape = list(shape)
        out_shape[dim] = num_indices
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        # strides
        x_stride0, x_stride1, x_stride2 = 1, 1, 1
        if x.dim() == 1:
            x_stride0 = x.shape[0]
        elif x.dim() == 2:
            x_stride0 = x.shape[1]
            x_stride1 = 1
        else:
            x_stride0 = x.shape[1] * x.shape[2]
            x_stride1 = x.shape[2]
            x_stride2 = 1

        out_stride0, out_stride1, out_stride2 = 1, 1, 1
        if out.dim() == 1:
            out_stride0 = out.shape[0]
        elif out.dim() == 2:
            out_stride0 = out.shape[1]
            out_stride1 = 1
        else:
            out_stride0 = out.shape[1] * out.shape[2]
            out_stride1 = out.shape[2]
            out_stride2 = 1

        dim0 = shape[0] if len(shape) > 0 else 1
        dim1 = shape[1] if len(shape) > 1 else 1
        dim2 = shape[2] if len(shape) > 2 else 1

        grid = (num_indices,)
        _index_select_kernel[grid](
            x, indices, out,
            x_stride0, x_stride1, x_stride2,
            out_stride0, out_stride1, out_stride2,
            dim0, dim1, dim2,
            num_indices,
            dim,
            BLOCK=1,
        )
        return out
