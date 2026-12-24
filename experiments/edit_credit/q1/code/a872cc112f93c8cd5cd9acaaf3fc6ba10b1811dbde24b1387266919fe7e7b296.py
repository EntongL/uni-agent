import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum(X_ptr, O_ptr, M, N):
    # Replicates the reference exactly:
    #     x = torch.transpose(x, 0, 1)      # T[n, m] = X[m, n]
    #     x = torch.cumsum(x, dim=1)        # out[n, m] = sum_{i<=n} T[i, m]
    # Per-element, without tl.trans / tl.cumsum.
    # Grid axis 0 covers n (0..N-1), axis 1 covers m (0..M-1).
    n = tl.program_id(0)
    m = tl.program_id(1)
    acc = tl.zeros((), tl.float32)
    for i in range(0, n + 1):
        acc += tl.load(X_ptr + m * N + i)
    tl.store(O_ptr + n * M + m, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        _transpose_cumsum[(N, M)](x, out, M, N)
        return out
