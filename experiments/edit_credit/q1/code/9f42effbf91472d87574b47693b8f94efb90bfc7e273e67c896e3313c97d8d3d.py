import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_kernel(
    x_ptr,
    out_ptr,
    repeats,
    num_rows,
    row_dim_size,
    in_row_stride,
    in_dim_stride,
    BLOCK: tl.constexpr,
):
    # out[i, j] = sum_{r in [0, repeats)} x[i, j * repeats + r]
    row = tl.program_id(0)
    if row >= num_rows:
        return
    row_start = row * in_row_stride
    for off in tl.range(0, row_dim_size, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < row_dim_size
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for r in tl.range(0, repeats):
            src = row_start + (cols * repeats + r) * in_dim_stride
            v = tl.load(x_ptr + src, mask=mask, other=0.0)
            acc += tl.where(v != v, 0.0, v)
        tl.store(out_ptr + row * row_dim_size + cols, acc, mask=mask)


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


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        if ndim == 1:
            # 1D: nansum over the only axis -> scalar
            out = torch.empty((1,), dtype=x.dtype, device=x.device)
            _nansum_reduce_kernel[(1,)](
                x, out, 1, x.shape[0], 1, 1, BLOCK=256)
            return out.reshape(())
        num_rows = x.shape[0]
        row_dim_size = x.shape[1]
        if self.dim == 1:
            # repeat_interleave along the column dim, then nansum
            out = torch.empty((num_rows, row_dim_size),
                              dtype=x.dtype, device=x.device)
            _repeat_interleave_nansum_kernel[(num_rows,)](
                x, out, self.repeats, num_rows, row_dim_size,
                x.stride(0), x.stride(1), BLOCK=256)
            return out
        # dim == 0: repeat_interleave along the row dim, then nansum
        out = torch.empty((num_rows, self.repeats * row_dim_size),
                          dtype=x.dtype, device=x.device)
        _repeat_interleave_nansum_kernel[(num_rows,)](
            x, out, self.repeats, num_rows, row_dim_size,
            x.stride(0), x.stride(1), BLOCK=256)
        return out
