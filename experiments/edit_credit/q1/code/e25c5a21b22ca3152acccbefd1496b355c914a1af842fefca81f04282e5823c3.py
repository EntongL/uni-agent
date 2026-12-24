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
    # One program handles one output "row" (row = pid).
    # For sel_dim == 1: output is (n_rows, n_sel); row indexes x rows.
    # For sel_dim == 0: output is (n_sel, n_cols); row indexes selected entries.
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)

    if sel_dim == 1:
        if pid >= n_rows:
            return
        mask = cols < n_sel
        idx = tl.load(index_ptr + cols, mask=mask, other=0)
        x_off = pid.to(tl.int64) * n_cols + idx
        vals = tl.load(x_ptr + x_off, mask=mask, other=0.0)
        tl.store(out_ptr + pid.to(tl.int64) * n_sel + cols, -vals, mask=mask)
    else:
        if pid >= n_sel:
            return
        idx = tl.load(index_ptr + pid)
        vals = tl.load(x_ptr + idx.to(tl.int64) * n_cols + cols, mask=cols < n_cols, other=0.0)
        tl.store(out_ptr + pid.to(tl.int64) * n_cols + cols, -vals, mask=cols < n_cols)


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
        BLOCK = 256
        if dim == 1:
            out = torch.empty((n_rows, n_sel), device=x.device, dtype=x.dtype)
            grid = (n_rows,)
            _index_select_neg_kernel[grid](
                x, out, index, n_rows, n_cols, n_sel, 1, BLOCK=BLOCK
            )
        else:
            out = torch.empty((n_sel, n_cols), device=x.device, dtype=x.dtype)
            grid = (n_sel,)
            _index_select_neg_kernel[grid](
                x, out, index, n_rows, n_cols, n_sel, 0, BLOCK=BLOCK
            )
        return out
