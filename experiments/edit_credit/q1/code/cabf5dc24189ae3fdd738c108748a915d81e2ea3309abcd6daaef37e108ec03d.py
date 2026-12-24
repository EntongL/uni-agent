import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(
    x_ptr, out_ptr,
    N: tl.constexpr, k: tl.constexpr,
):
    j = tl.program_id(0)
    rows = tl.arange(0, N)
    # torch.tril sets upper triangle to 0, not -inf
    col_vals = tl.load(x_ptr + rows * N + j, mask=rows >= j, other=0.0)
    work = col_vals
    for idx in tl.range(k):
        m = tl.max(work)
        pos = tl.argmax(work, 0)
        tl.store(out_ptr + idx * N + j, m)
        work = tl.where(rows == pos, float('-inf'), work)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        N = x.shape[0]
        out = torch.empty((self.k, N), dtype=x.dtype, device=x.device)
        _tril_topk_kernel[(N,)](x, out, N, self.k)
        return out
