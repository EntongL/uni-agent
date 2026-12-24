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
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x = tl.load(X + pid * N + offs_n, mask=mask, other=0.0)
    s = tl.sum(x, axis=0)
    mval = tl.load(MEAN)
    val = s / N + mval
    tl.store(OUT + pid, val)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        xf = self.flatten(x)
        if self.mean_dim < 0:
            self.mean_dim = xf.dim() + self.mean_dim
        M, N = xf.shape[0], xf.shape[1]
        out = torch.empty((M,), dtype=xf.dtype, device=xf.device)
        BLOCK_N = triton.next_power_of_2(N)
        _flatten_mean_kernel[(M,)](
            xf, out, self.mean, M, N,
            BLOCK_N=BLOCK_N,
        )
        return out
