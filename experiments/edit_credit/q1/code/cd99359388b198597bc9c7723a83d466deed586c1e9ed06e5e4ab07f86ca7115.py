import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_kernel(
    x_ptr,
    out_ptr,
    repeats,
    dim,
    num_rows,
    row_dim_size,
    in_row_stride,
    out_row_stride,
    in_dim_stride,
    out_dim_stride,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    row_start = row * in_row_stride
    for off in tl.range(0, row_dim_size, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < row_dim_size
        # gather the `repeats` consecutive elements that interleave maps to
        # this output column; nan_to_num treats NaN as 0
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for r in tl.range(0, repeats):
            src = row_start + (cols * repeats + r) * in_dim_stride
            v = tl.load(x_ptr + src, mask=mask, other=0.0)
            acc += tl.where(tl.isnan(v), 0.0, v)
        dst = row * out_row_stride + cols * out_dim_stride
        tl.store(out_ptr + dst, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        if ndim == 1:
            num_rows = 1
            row_dim_size = x.shape[0]
            in_row_stride = 1
            out_row_stride = 1
            in_dim_stride = 1
            out_dim_stride = 1
        else:
            num_rows = x.shape[0]
            row_dim_size = x.shape[1]
            in_row_stride = x.stride(0)
            in_dim_stride = x.stride(1)
            out_row_stride = self.repeats * row_dim_size
            out_dim_stride = 1
        out = torch.empty((num_rows, self.repeats * row_dim_size),
                          dtype=x.dtype, device=x.device)
        BLOCK = 256
        _repeat_interleave_nansum_kernel[(num_rows,)](
            x,
            out,
            self.repeats,
            self.dim,
            num_rows,
            row_dim_size,
            in_row_stride,
            out_row_stride,
            in_dim_stride,
            out_dim_stride,
            BLOCK=BLOCK,
        )
        return out
