import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Y, N, M):
    # Batch-major layout: x[i, j] is at flat index i * M + j.
    # Each program handles one column j and walks all rows i,
    # computing the running sum of log(x[i, j]) over i (cumsum dim 0).
    j = tl.program_id(0)
    run = 0.0
    for i in range(N):
        v = tl.load(X + i * M + j)
        run += tl.log(v)
        tl.store(Y + i * M + j, run)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, M = x.shape
        y = torch.empty_like(x)
        _log_cumsum_kernel[(M,)](x, y, N, M)
        return y
