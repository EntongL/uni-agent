import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    X,            # contiguous input, shape (..., D, ...) with reduced dim contiguous
    OUT,          # output, shape (M,)
    mean,         # scalar parameter
    M, D,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * D
    offs_d = tl.arange(0, BLOCK_D)
    mask = offs_d < D
    x = tl.load(X + base + offs_d, mask=mask, other=0.0)
    s = tl.sum(x, axis=0)
    mval = tl.load(mean)
    out = s / D + mval
    tl.store(OUT + pid, out)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        D = x.shape[self.mean_dim]
        M = x.numel() // D
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        mean_flat = self.mean.reshape(())

        BLOCK_D = max(16, triton.next_power_of_2(D))
        grid = (M,)
        _flatten_mean_kernel[grid](
            x, out, mean_flat, M, D,
            BLOCK_D=BLOCK_D,
        )
        return out
