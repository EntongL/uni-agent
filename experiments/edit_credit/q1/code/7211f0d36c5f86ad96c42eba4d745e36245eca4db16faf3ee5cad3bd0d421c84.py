import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_neg_kernel(
    x_ptr, index_ptr, out_ptr,
    dim0, dim1, n_idx,
    dim,
    BLOCK: tl.constexpr,
):
    # Each program handles one index (one row of the result) and loops
    # over the feature dimension in tiles.
    pid = tl.program_id(0)
    idx = tl.load(index_ptr + pid)  # selected index into the dim axis

    # Source row offset and destination row offset depending on dim.
    if dim == 0:
        # result[i, f] = -x[idx_i, f]; rows of length dim1
        src_row = idx.to(tl.int64) * dim1
        dst_row = pid.to(tl.int64) * dim1
        row_len = dim1
    else:
        # result[f, i] = -x[f, idx_i]; columns of length dim0
        src_row = idx.to(tl.int64)
        dst_row = pid.to(tl.int64)
        row_len = dim0

    for start in range(0, row_len, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < row_len
        vals = tl.load(x_ptr + src_row + offs, mask=mask)
        tl.store(out_ptr + dst_row + offs, -vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, dim, index):
        dim = int(dim)
        index = index.to(torch.int64)
        if x.dim() != 2:
            return -torch.index_select(x, dim, index)
        dim0, dim1 = x.shape
        n_idx = index.numel()
        out = torch.empty((n_idx, dim1) if dim == 0 else (dim0, n_idx),
                          dtype=x.dtype, device=x.device)
        if out.numel() == 0:
            return out
        BLOCK = 128
        grid = (n_idx,)
        _index_select_neg_kernel[grid](
            x, index, out,
            dim0, dim1, n_idx,
            dim,
            BLOCK=BLOCK,
        )
        return out
