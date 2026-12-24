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
    sel_dim,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_sel

    idx = tl.load(index_ptr + cols, mask=mask, other=0)

    if sel_dim == 0:
        # x (n_rows, n_cols); out (n_sel, n_cols); out[sel, col] = -x[idx[sel], col]
        x_off = idx.to(tl.int64) * n_cols + cols
        vals = tl.load(x_ptr + x_off, mask=mask, other=0.0)
        neg = tl.zeros_like(vals) - vals
        tl.store(out_ptr + cols, neg, mask=mask)
    else:
        # x (n_rows, n_cols); out (n_rows, n_sel); out[row, sel] = -x[row, idx[sel]]
        row = pid
        x_off = row.to(tl.int64) * n_cols + idx
        vals = tl.load(x_ptr + x_off, mask=mask, other=0.0)
        neg = tl.zeros_like(vals) - vals
        tl.store(out_ptr + row.to(tl.int64) * n_sel + cols, neg, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, dim, index):
        dim = int(dim)
        x = x.contiguous()
        index = index.contiguous().to(torch.int64)
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        n_sel = index.shape[0]
        BLOCK = 64
        if dim == 0:
            out = torch.empty((n_sel, n_cols), device=x.device, dtype=x.dtype)
            grid = (triton.cdiv(n_sel, BLOCK),)
            _index_select_neg_kernel[grid](
                x, out, index, n_rows, n_cols, n_sel, 0, BLOCK=BLOCK
            )
        else:
            out = torch.empty((n_rows, n_sel), device=x.device, dtype=x.dtype)
            grid = (n_rows,)
            _index_select_neg_kernel[grid](
                x, out, index, n_rows, n_cols, n_sel, 1, BLOCK=BLOCK
            )
        return out
