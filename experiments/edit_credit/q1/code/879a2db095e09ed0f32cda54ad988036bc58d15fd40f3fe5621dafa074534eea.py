import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_neg_kernel(
    X, IDX, OUT,
    n_out,
    n_dim,
    before,
    after,
    BLOCK: tl.constexpr,
):
    # 2D logical view: row = element before the selected dim,
    # col = element within the selected dim.
    # out[row, k] = -x[row, idx[k]]
    pid = tl.program_id(0)
    idx = tl.load(IDX + pid)

    cols = tl.arange(0, BLOCK)
    mask = cols < n_out
    # source column index for this output position k
    src_col = tl.load(IDX + cols, mask=mask, other=0)

    # out offset = row * n_out + k
    # x offset   = row * n_dim + src_col
    row = pid // n_out
    k = pid % n_out
    out_offs = pid

    x_offs = row * n_dim + src_col
    vals = tl.load(X + x_offs, mask=mask, other=0.0)
    tl.store(OUT + out_offs, -vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, dim, index):
        x = x.contiguous()
        index = index.contiguous()
        shape = list(x.shape)
        n_idx = index.shape[0]
        n_dim = shape[dim]
        before = 1
        for d in range(dim):
            before *= shape[d]
        after = 1
        for d in range(dim + 1, len(shape)):
            after *= shape[d]
        n_out = n_idx * after

        out_shape = shape[:dim] + [n_idx] + shape[dim + 1:]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        BLOCK = triton.next_power_of_2(n_out)
        grid = (before * n_idx,)
        _index_select_neg_kernel[grid](
            x, index, out,
            n_out, n_dim, before, after,
            BLOCK=BLOCK,
        )
        return out
