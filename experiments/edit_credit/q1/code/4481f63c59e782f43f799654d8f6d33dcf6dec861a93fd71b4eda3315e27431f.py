import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    X,            # flattened input, shape (M, D)
    OUT,          # output, shape (M,)
    mean,         # scalar parameter
    M, D,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask = (offs_m[:, None] < M) & (offs_d[None, :] < D)
    x = tl.load(X + offs_m[:, None] * D + offs_d[None, :], mask=mask, other=0.0)
    s = tl.sum(x, axis=1)
    mval = tl.load(mean)
    out = s / D + mval
    tl.store(OUT + offs_m, out, mask=offs_m < M)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        M = x.numel() // x.shape[self.mean_dim]
        D = x.shape[self.mean_dim]
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        mean_flat = self.mean.reshape(())

        BLOCK_D = max(16, triton.next_power_of_2(D))
        BLOCK_M = 4
        grid = (triton.cdiv(M, BLOCK_M),)
        _flatten_mean_kernel[grid](
            x, out, mean_flat, M, D,
            BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D,
        )
        return out
