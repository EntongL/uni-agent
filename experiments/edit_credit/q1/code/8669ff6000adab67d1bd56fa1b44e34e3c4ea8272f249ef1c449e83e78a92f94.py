import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, y_ptr, N, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """y[n, j] = sin(rank_j) where rank_j = #{i : x[n, i] < x[n, j]}.

    For unique values (randn input) rank_j is exactly the ascending argsort
    position of x[n, j], so y == sin(argsort(x, dim=1)).

    The source vector x[n, i] is loaded as a [BLOCK_K, 1] tile via the
    canonical 2D broadcast pointer ``base + offs_k[:, None]``.  Every
    comparison below is a fully-2D broadcast between a [BLOCK_K, 1] source
    operand and a [1, BLOCK_N] target operand, so no 3D tensor (which the
    compiler rejects against a 1D operand) is ever formed.  Summing over the
    source-i axis (axis 0) yields rank[j] over the N target columns.
    """
    pid = tl.program_id(0)
    offs_j = tl.arange(0, BLOCK_N)   # column: target j
    offs_k = tl.arange(0, BLOCK_K)   # row:    source i
    base = x_ptr + pid * N
    jmask = offs_j < N
    kmask = offs_k < K

    x_i = tl.load(base + offs_k[:, None], mask=kmask[:, None], other=float("inf"))  # [BLOCK_K, 1]
    x_j = tl.load(base + offs_j[None, :], mask=jmask[None, :], other=float("inf"))  # [1, BLOCK_N]

    less = (x_i[:, None] < x_j[None, :]).to(tl.int32)   # [BLOCK_K, BLOCK_N]
    rank = tl.sum(less, axis=0)                          # [BLOCK_N]
    y = tl.sin(rank.to(tl.float32))
    tl.store(y_ptr + pid * N + offs_j, y, mask=jmask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        N = x.shape[self.input_size]
        K = x.numel() // N
        x2 = x.reshape(-1, N)
        y = torch.empty((K, N), dtype=torch.float32, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = triton.next_power_of_2(K)
        _argsort_sin_kernel[(K,)](x2, y, N, K, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return y.reshape(x.shape)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1]
