import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_neg_kernel(
    x_ptr,
    index_ptr,
    out_ptr,
    dim,
    num_rows,      # size of x along dim 0 (rows)
    row_stride,    # stride between consecutive rows in x (elements)
    index_len,     # number of selected indices
    n_cols,        # number of columns (elements per row)
    BLOCK: tl.constexpr,
):
    # One program handles one selected index (one output row).
    idx = tl.program_id(0)
    if idx >= index_len:
        return

    row_idx = tl.load(index_ptr + idx)

    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols

    src = x_ptr + row_idx * row_stride + cols
    vals = tl.load(src, mask=mask)
    out = -vals

    dst = out_ptr + idx * n_cols + cols
    tl.store(dst, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, dim, index):
        # Handle 2D x with dim in {0, 1}.
        if x.dim() == 2:
            n_rows, n_cols = x.shape
            if dim == 1:
                # Output shape: (num_rows, index_len)
                # out[r, k] = -x[r, index[k]]
                index_len = index.shape[0]
                out = torch.empty((n_rows, index_len), dtype=x.dtype, device=x.device)
                # Treat columns of x as the vector; rows of x as "programs".
                BLOCK = triton.next_power_of_2(n_cols)
                grid = (n_rows,)
                _index_select_neg_kernel[grid](
                    x, index, out,
                    1,
                    n_rows,
                    n_cols,       # row stride in elements
                    index_len,
                    n_cols,
                    BLOCK=BLOCK,
                )
                return out
            else:
                # dim == 0: output shape (index_len, n_cols)
                index_len = index.shape[0]
                out = torch.empty((index_len, n_cols), dtype=x.dtype, device=x.device)
                BLOCK = triton.next_power_of_2(n_cols)
                grid = (index_len,)
                _index_select_neg_kernel[grid](
                    x, index, out,
                    0,
                    n_rows,
                    n_cols,
                    index_len,
                    n_cols,
                    BLOCK=BLOCK,
                )
                return out
        # Fallback: use PyTorch for non-2D cases (not expected by reference).
        return torch.neg(torch.index_select(x, dim, index))
