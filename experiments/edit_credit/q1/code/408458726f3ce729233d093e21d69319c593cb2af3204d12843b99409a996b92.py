import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1_kernel(x_ptr, out_ptr, row_stride, col_stride, N,
                        BLOCK_SIZE: tl.constexpr):
    # One program per row.
    #   dim == -1 / 1  -> each program handles a real row (row_stride, col_stride set)
    #   dim == 0 / mid -> tensor is viewed as (1, N); single program scans the whole
    #                     flattened tensor (row_stride=0, col_stride=1, N=total).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * row_stride + offs * col_stride, mask=mask, other=0.0)
    cs = tl.cumsum(x, axis=0)
    cs = cs - 1.0
    tl.store(out_ptr + row * row_stride + offs * col_stride, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = self.dtype if self.dtype is not None else x.dtype
        d = self.dim
        ndim = x.dim()
        if d < 0:
            d = ndim + d
        if d >= ndim:
            d = ndim - 1

        if d == ndim - 1:
            work = x
            out = torch.empty_like(x, dtype=dtype)
            N = x.shape[d]
            row_stride = x.stride(d - 1) if d >= 1 else 1
            col_stride = x.stride(d)
            rows = x.numel() // N
        else:
            work = x.reshape(1, -1)
            out = torch.empty((1, x.numel()), dtype=dtype)
            N = x.numel()
            row_stride = 0
            col_stride = 1
            rows = 1

        BLOCK_SIZE = triton.next_power_of_2(N)
        _cumsum_sub1_kernel[(rows,)](
            work, out, row_stride, col_stride, N, BLOCK_SIZE=BLOCK_SIZE,
        )

        if d != ndim - 1:
            out = out.reshape(x.shape)
        return out
