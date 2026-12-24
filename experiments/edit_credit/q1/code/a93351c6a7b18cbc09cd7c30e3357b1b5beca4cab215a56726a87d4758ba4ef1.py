import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_neg_kernel(
    x_ptr,
    index_ptr,
    out_ptr,
    n_cols,           # number of elements per output row
    n_rows,           # number of output rows
    x_row_stride,     # x stride (elements) between consecutive dim0 positions
    x_col_stride,     # x stride (elements) between consecutive dim1 positions
    out_row_stride,   # out stride (elements) between consecutive rows
    index_len,        # number of selected indices
    BLOCK: tl.constexpr,
):
    # One program handles one output row (one selected index).
    idx = tl.program_id(0)
    if idx >= n_rows:
        return

    sel = tl.load(index_ptr + idx)

    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols

    # src = x[sel, cols] for dim==1 ; x[cols, sel] for dim==0
    src = x_ptr + sel * x_row_stride + cols * x_col_stride
    vals = tl.load(src, mask=mask)
    out = -vals

    dst = out_ptr + idx * out_row_stride + cols
    tl.store(dst, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, dim, index):
        if x.dim() == 2:
            n0, n1 = x.shape
            index_len = index.shape[0]
            if dim == 1:
                # output shape (n0, index_len); out[r, k] = -x[r, index[k]]
                out = torch.empty((n0, index_len), dtype=x.dtype, device=x.device)
                n_cols = n1
                n_rows = n0
                x_row_stride = n1
                x_col_stride = 1
                out_row_stride = index_len
                BLOCK = triton.next_power_of_2(n_cols)
                grid = (n_rows,)
            else:
                # dim == 0; output shape (index_len, n1); out[k, c] = -x[index[k], c]
                out = torch.empty((index_len, n1), dtype=x.dtype, device=x.device)
                n_cols = n1
                n_rows = index_len
                x_row_stride = 1
                x_col_stride = n0
                out_row_stride = n1
                BLOCK = triton.next_power_of_2(n_cols)
                grid = (n_rows,)

            _index_select_neg_kernel[grid](
                x, index, out,
                n_cols, n_rows,
                x_row_stride, x_col_stride, out_row_stride,
                index_len,
                BLOCK=BLOCK,
            )
            return out
        return torch.neg(torch.index_select(x, dim, index))
