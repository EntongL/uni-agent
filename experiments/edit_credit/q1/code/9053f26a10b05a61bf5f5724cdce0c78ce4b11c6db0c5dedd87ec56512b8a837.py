import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    X, OUT, mean, D, BLOCK_D: tl.constexpr,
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
        M = x.numel()
        D = 1
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        mean_flat = self.mean.reshape(())
        BLOCK_D = 1
        grid = (M,)
        _flatten_mean_kernel[grid](x, out, mean_flat, D, BLOCK_D=BLOCK_D)
        return out
