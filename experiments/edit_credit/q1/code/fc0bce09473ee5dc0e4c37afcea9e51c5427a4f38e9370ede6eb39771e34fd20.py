import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    X,           # pointer to flattened input (2D, contiguous)
    OUT,         # pointer to 1D output
    MEAN,        # pointer to scalar parameter
    M, N,        # rows, cols of flattened input
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    base = X + pid * N
    s = tl.zeros((), dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask = offs_n < N
        x = tl.load(base + offs_n, mask=mask, other=0.0)
        s += tl.sum(x, axis=0)
    mval = tl.load(MEAN)
    val = s / N + mval
    tl.store(OUT + pid, val)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        if self.mean_dim < 0:
            mean_dim = x.dim() + self.mean_dim
        else:
            mean_dim = self.mean_dim
        M = 1
        for i in range(mean_dim):
            M *= x.shape[i]
        N = 1
        for i in range(mean_dim + 1, x.dim()):
            N *= x.shape[i]
        xf = x.reshape(M, N)
        out = torch.empty((M,), dtype=xf.dtype, device=xf.device)
        _flatten_mean_kernel[(M,)](
            xf, out, self.mean, M, N,
            BLOCK_N=1024,
        )
        return out
