import torch
import triton
import triton.language as tl


@triton.jit
def _nansum_reduce_kernel(
    x_ptr,
    out_ptr,
    num_rows,
    row_dim_size,
    in_row_stride,
    in_dim_stride,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    row_start = row * in_row_stride
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in tl.range(0, row_dim_size, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < row_dim_size
        v = tl.load(x_ptr + row_start + cols * in_dim_stride,
                    mask=mask, other=0.0)
        acc += tl.where(v != v, 0.0, v)
    tl.store(out_ptr + row, tl.sum(acc))


@triton.jit
def _nansum_dim0_kernel(
    x_ptr,
    out_ptr,
    num_rows,
    num_cols,
    in_row_stride,
    in_dim_stride,
    BLOCK: tl.constexpr,
):
    col = tl.program_id(0)
    if col >= num_cols:
        return
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in tl.range(0, num_rows, BLOCK):
        rows = off + tl.arange(0, BLOCK)
        mask = rows < num_rows
        v = tl.load(x_ptr + rows * in_row_stride + col * in_dim_stride,
                    mask=mask, other=0.0)
        acc += tl.where(v != v, 0.0, v)
    tl.store(out_ptr + col, tl.sum(acc))


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        if ndim == 1:
            out = torch.empty((1,), dtype=x.dtype, device=x.device)
            _nansum_reduce_kernel[(1,)](
                x, out, 1, x.shape[0], 1, 1, BLOCK=256)
            return out.reshape(())
        if self.dim == 1:
            num_rows = x.shape[0]
            row_dim_size = x.shape[1]
            out = torch.empty((num_rows,), dtype=x.dtype, device=x.device)
            _nansum_reduce_kernel[(num_rows,)](
                x, out, num_rows, row_dim_size,
                x.stride(0), x.stride(1), BLOCK=256)
            return out
        # dim == 0: nansum along axis 0 -> shape (num_cols,)
        num_rows = x.shape[0]
        num_cols = x.shape[1]
        out = torch.empty((num_cols,), dtype=x.dtype, device=x.device)
        _nansum_dim0_kernel[(num_cols,)](
            x, out, num_rows, num_cols,
            x.stride(0), x.stride(1), BLOCK=256)
        return out
