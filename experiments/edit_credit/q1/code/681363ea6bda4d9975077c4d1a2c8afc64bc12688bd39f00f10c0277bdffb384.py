import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr, N, K):
    # x is (N, N). Apply tril (keep lower triangle incl diagonal), then
    # topk along dim=0 (rows) with k=K. Result shape (K, N).
    # For each column j, gather values x[i, j] for i >= j (tril keeps i>=j),
    # find top K among them, store sorted descending into out[r, j].
    # N is small; do it in one program.
    j = tl.arange(0, N)
    i = tl.arange(0, N)
    # load full matrix: x[i, j]
    vals = tl.load(x_ptr + i * N + j, mask=(i[:, None] >= j[None, :]), other=float('-inf'))
    # vals[i, j] = x[i, j] if i >= j else -inf
    # For each column j, we need top K of vals[:, j]
    # Do iterative argmax K times
    for r in range(K):
        col = vals  # (N, N), we operate per column
        # max along axis 0 (i axis) for each column
        m = tl.max(col, axis=0)  # (N,)
        # argmax along axis 0
        idx = tl.argmax(col, axis=0)  # (N,)
        # store out[r, j] = m[j]
        tl.store(out_ptr + r * N + j, m)
        # mask out the selected element so next iteration picks next max
        # build mask where i == idx[j]
        sel = (i[:, None] == idx[None, :])
        vals = tl.where(sel, float('-inf'), vals)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        out = torch.empty((self.k, N), device=x.device, dtype=x.dtype)
        _tril_topk_kernel[(1,)](x, out, N, self.k)
        return out
