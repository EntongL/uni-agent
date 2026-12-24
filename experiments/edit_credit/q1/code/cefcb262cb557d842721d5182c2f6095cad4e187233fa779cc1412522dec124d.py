import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    X, OUT, mean, B, D, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * D
    acc = tl.zeros((BLOCK_D,), dtype=X.dtype.element_ty)
    for start in range(0, D, BLOCK_D):
        offs = start + tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(X + base + offs, mask=mask, other=0.0)
        acc += x
    s = tl.sum(acc, axis=0)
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
        B = x.shape[0]
        D = x.numel() // B
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        mean_flat = self.mean.reshape(())
        BLOCK_D = 1024
        grid = (B,)
        _flatten_mean_kernel[grid](x, out, mean_flat, B, D, BLOCK_D=BLOCK_D)
        return out
