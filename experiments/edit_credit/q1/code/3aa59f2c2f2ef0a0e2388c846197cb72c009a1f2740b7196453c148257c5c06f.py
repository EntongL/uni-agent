import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, N, M, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    col_mask = cols < M
    # x shape: (K, N, M) -> for a given output index over (N*M), row = k*N + n
    n = row // M
    k = row // (N * M)
    base = k * N * M + n * M
    vals = tl.load(X + base + cols, mask=col_mask, other=float('inf'))
    m = tl.min(vals, axis=0)
    tl.store(Out + row, m * m, mask=col_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        shape = x.shape
        K = shape[0]
        N = shape[1]
        M = shape[2]
        out = torch.empty((K, N), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(M)
        _min_mul_kernel[(K * N,)](x, out, N, M, BLOCK=BLOCK)
        return out
