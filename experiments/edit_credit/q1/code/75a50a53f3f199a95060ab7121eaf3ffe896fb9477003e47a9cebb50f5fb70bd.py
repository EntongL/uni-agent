import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_gather_flip_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    x_row = tl.load(x_ptr + row * N + cols)

    # Compute ascending rank of each element with tie-breaking by position
    x_i = x_row[:, None]  # (BLOCK_N, 1)
    x_j = x_row[None, :]  # (1, BLOCK_N)
    col_i = cols[:, None]  # (BLOCK_N, 1)
    col_j = cols[None, :]  # (1, BLOCK_N)

    # less[p, q] = 1 if x[q] < x[p]
    less = (x_j < x_i).to(tl.int32)
    # eq_before[p, q] = 1 if x[q] == x[p] and q < p
    eq_before = ((x_j == x_i) & (col_j < col_i)).to(tl.int32)

    # rank[p] = number of elements with strictly smaller value + ties before p
    rank = tl.sum(less + eq_before, axis=1)  # (BLOCK_N,)

    # Flipped: ascending rank r maps to output position N-1-r
    out_pos = (N - 1) - rank

    tl.store(out_ptr + row * N + out_pos, x_row)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super(ModelNew, self).__init__()
        self.dimension = dimension

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        _argsort_gather_flip_kernel[(M,)](x, out, N, BLOCK_N=N)
        return out
