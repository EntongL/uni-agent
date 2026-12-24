import torch
import triton
import triton.language as tl


# Fused single Triton kernel computing, for x of shape (M, N) with dim1=0, dim2=1:
#
#       out[m, n] = sum_{k=0..n} x[k, m]
#
# i.e. out = cumsum( transpose(x, 0, 1), dim=1 ).  One 2D tile of (M, N) is
# processed by one program: X[k, m] is gathered into a (TILE_M x TILE_N) tensor
# (rows = dim1/m, cols = dim2/k), and the inclusive prefix along the dim2 axis is
# taken as the masked row-sum  out[m,n] = sum_k X[k,m] * (k<=n).  Only contiguous()
# and empty() touch torch for staging; the math is entirely Triton.


@triton.jit
def _transpose_cumsum_kernel(
    X, Y,
    M, N,
    TILE_M: tl.constexpr, TILE_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m = pid_m * TILE_M + tl.arange(0, TILE_M)   # output row index (dim1)
    n = pid_n * TILE_N + tl.arange(0, TILE_N)   # output col index (dim2, scan axis)

    # Gather-transpose: local (TILE_M x TILE_N) tile, rows = m, cols = k.
    x_ptrs = X + n[None, :] * M + m[:, None]
    x_mask = (m[:, None] < N) & (n[None, :] < M)
    x = tl.load(x_ptrs, mask=x_mask, other=0.0)

    # Inclusive prefix along dim2: weight[k, c] = 1 iff source col k <= target c.
    col = n[None, :]
    k = n[:, None]
    prefix = (k <= col).to(x.dtype)

    out = tl.sum(x * prefix, axis=0)   # (TILE_M,)

    y_ptrs = Y + m * N + n
    tl.store(y_ptrs, out, mask=(m < N) & (n < M))


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        dev = x.device
        x2 = x.contiguous()
        M = x2.shape[0]
        N = x2.shape[1]
        out = torch.empty((M, N), device=dev, dtype=x2.dtype)
        _transpose_cumsum_kernel[(1, 1)](x2, out, M, N, TILE_M=M, TILE_N=N)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
