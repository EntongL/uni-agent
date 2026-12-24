import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, Y, M, N, dim, BLOCK_SIZE: tl.constexpr):
    """Stable argsort of X along the last dim (size N) for each row, then sin.

    For each output position i (0..N-1) of a row, the stable argsort rank is
    rank_i = #{j: x_j < x_i} + #{j<i: x_j == x_i}, which equals the stable
    position of element i.  We build a one-hot row r_i of length N and compute
    out[i] = sin(sum_j r_i[j] * j) = sin(index of the i-th sorted element).
    """
    pid_m = tl.program_id(0)
    base = X + pid_m * N
    ybase = Y + pid_m * N

    i = tl.arange(0, BLOCK_SIZE)
    j = tl.arange(0, BLOCK_SIZE)

    xi = tl.load(base + i)
    xj = tl.load(base + j)

    less = tl.sum((xi[:, None] < xj[None, :]).to(tl.int32), 1)
    eq = tl.sum((xi[:, None] == xj[None, :]).to(tl.int32) * (j[None, :] < i[:, None]).to(tl.int32), 1)
    rank = less + eq

    rmat = (i[:, None] == rank[None, :]).to(tl.float32)
    out = tl.sin(tl.sum(rmat * j[None, :].to(tl.float32), 1))
    tl.store(ybase + i, out)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        dim = self.input_size
        M, N = x.shape
        y = torch.empty_like(x)
        _argsort_sin_kernel[(M,)](x, y, M, N, dim, BLOCK_SIZE=N)
        return y
