import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_neg_kernel(
    x_ptr,
    out_ptr,
    index_ptr,
    n_rows,
    n_cols,
    n_sel,
    sel_dim,  # 0 if selecting along dim 0, 1 if along dim 1
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols

    if sel_dim == 0:
        # output is (n_sel, n_cols)
        # x is (n_rows, n_cols), out[sel, col] = -x[index[sel], col]
        idx = tl.load(index_ptr + cols, mask=mask, other=0)
        x_off = idx.to(tl.int64) * n_cols + cols
        vals = tl.load(x_ptr + x_off, mask=mask, other=0.0)
        tl.store(out_ptr + cols, -vals, mask=mask)
    else:
        # output is (n_rows, n_sel)
        # x is (n_rows, n_cols), out[row, sel] = -x[row, index[sel]]
        row = pid
        idx = tl.load(index_ptr + cols, mask=mask, other=0)
        x_off = row.to(tl.int64) * n_cols + idx
        vals = tl.load(x_ptr + x_off, mask=mask, other=0.0)
        tl.store(out_ptr + row.to(tl.int64) * n_sel + cols, -vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, dim, index):
        dim = int(dim)
        x = x.contiguous()
        if dim == 0:
            n_rows = x.shape[0]
            n_cols = x.shape[1]
            n_sel = index.shape[0]
            out = torch.empty((n_sel, n_cols), device=x.device, dtype=x.dtype)
            BLOCK = 256
            grid = (triton.cdiv(n_cols, BLOCK),)
            _index_select_neg_kernel[grid](
                x, out, index, n_rows, n_cols, n_sel, 0, BLOCK=BLOCK
            )
        else:
            n_rows = x.shape[0]
            n_cols = x.shape[1]
            n_sel = index.shape[0]
            out = torch.empty((n_rows, n_sel), device=x.device, dtype=x.dtype)
            BLOCK = 256
            grid = (n_rows,)
            _index_select_neg_kernel[grid](
                x, out, index, n_rows, n_cols, n_sel, 1, BLOCK=BLOCK
            )
        return out
