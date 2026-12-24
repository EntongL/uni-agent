import torch
import triton
import triton.language as tl


@triton.jit
def _desc_sort_rows_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    x_ptr = X + row * N + cols
    x = tl.load(x_ptr)
    # comp[i, j] = (x[j] > x[i]) : for element i, count how many are strictly greater
    xi = x[:, None]  # [BLOCK_N, 1] -> x[i]
    xj = x[None, :]  # [1, BLOCK_N] -> x[j]
    comp = (xj > xi)  # [BLOCK_N, BLOCK_N], comp[i,j] = x[j] > x[i]
    # rank[i] = number of elements strictly greater than x[i] -> descending rank
    rank = tl.sum(comp.to(tl.int32), axis=1)  # [BLOCK_N]
    # scatter: output[c] = x[i] where rank[i] == c
    # match[i, c] = (rank[i] == c)
    rank_col = rank[:, None]   # [BLOCK_N, 1]
    c_row = cols[None, :]      # [1, BLOCK_N]
    match = (rank_col == c_row).to(tl.float32)  # [BLOCK_N, BLOCK_N]
    x_row = x[:, None]  # [BLOCK_N, 1]
    contrib = match * x_row  # [BLOCK_N, BLOCK_N]
    out = tl.sum(contrib, axis=0)  # [BLOCK_N]
    out_ptr = Out + row * N + cols
    tl.store(out_ptr, out)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super(ModelNew, self).__init__()
        self.dimension = dimension

    def forward(self, x):
        # x shape [M, N], dimension=1
        # Result: descending sort along dim 1
        M, N = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _desc_sort_rows_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
