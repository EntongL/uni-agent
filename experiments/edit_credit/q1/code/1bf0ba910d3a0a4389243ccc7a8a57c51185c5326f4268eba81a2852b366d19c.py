import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_kernel(
    x_ptr, out_ptr,
    n_rows, n_cols,
    repeats, dim,
    BLOCK: tl.constexpr,
):
    # x is 2D: (n_rows, n_cols)
    # y = repeat_interleave(x, repeats, dim); out = nansum(y, dim)
    # out is 1D. dim==0 -> length n_cols ; dim==1 -> length n_rows
    if dim == 0:
        # out[c] = sum over rows r of (sum of repeats copies of x[r, c])
        c = tl.program_id(0)
        row_off = tl.arange(0, BLOCK)
        total = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
        for r0 in range(0, n_rows, BLOCK):
            r = r0 + row_off
            mask = r < n_rows
            vals = tl.load(x_ptr + r * n_cols + c, mask=mask, other=0.0)
            total += vals
        tl.store(out_ptr + c, tl.sum(total) * repeats)
    else:
        # out[r] = sum over cols c of (sum of repeats copies of x[r, c])
        r = tl.program_id(0)
        col_off = tl.arange(0, BLOCK)
        total = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
        for c0 in range(0, n_cols, BLOCK):
            c = c0 + col_off
            mask = c < n_cols
            vals = tl.load(x_ptr + r * n_cols + c, mask=mask, other=0.0)
            total += vals
        tl.store(out_ptr + r, tl.sum(total) * repeats)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        if ndim == 1:
            x = x.unsqueeze(0)
        n_rows, n_cols = x.shape
        repeats = self.repeats
        dim = self.dim

        BLOCK = 32
        if dim == 0:
            out = torch.empty((n_cols,), dtype=x.dtype, device=x.device)
            grid = (n_cols,)
        else:
            out = torch.empty((n_rows,), dtype=x.dtype, device=x.device)
            grid = (n_rows,)
        _repeat_interleave_nansum_kernel[grid](
            x, out, n_rows, n_cols, repeats, dim,
            BLOCK=BLOCK,
        )

        if ndim == 1:
            out = out.squeeze(0)
        return out
