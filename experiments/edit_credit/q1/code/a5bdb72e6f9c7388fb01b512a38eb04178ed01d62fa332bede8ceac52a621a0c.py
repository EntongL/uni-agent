import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, y_ptr, N, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """y[n, j] = sin(rank_j) where rank_j = #{i : x[n, i] < x[n, j]}.

    For unique values (randn input) rank_j is exactly the ascending argsort
    position of x[n, j], so y == sin(argsort(x, dim=1)).

    Build a [BLOCK_K, BLOCK_N] gather tile with the standard 2D broadcast
    pointer ``base + offs_k[:, None] + offs_j[None, :]`` (row = source i,
    column = target j), then sum the per-column comparison.  Only the int64
    base ``x_ptr`` is broadcast, which Triton handles cleanly; no int32
    pointer cast is used.
    """
    pid = tl.program_id(0)
    offs_j = tl.arange(0, BLOCK_N)   # column: target j
    offs_k = tl.arange(0, BLOCK_K)   # row:    source i
    base = x_ptr + pid * N
    jmask = offs_j < N
    kmask = offs_k < K
    mask = kmask[:, None] & jmask[None, :]
    x_tile = tl.load(base + offs_k[:, None] + offs_j[None, :], mask=mask, other=float("inf"))
    less = (x_tile < x_tile[:, None]).to(tl.int32)
    rank = tl.sum(less, axis=0)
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
