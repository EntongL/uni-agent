import torch
import triton
import triton.language as tl


@triton.jit
def _equal_kernel(X1, X2, OUT, N, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK
    mask = off + tl.arange(0, BLOCK) < N
    a = tl.load(X1 + off + tl.arange(0, BLOCK), mask=mask, other=0.0)
    b = tl.load(X2 + off + tl.arange(0, BLOCK), mask=mask, other=0.0)
    diff = tl.abs(a - b)
    tl.store(OUT, tl.max(diff, axis=0) < 1e-6)


@triton.jit
def _cat_kernel(X1, X2, OUT, N, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK
    idx = off + tl.arange(0, BLOCK)
    mask = idx < 2 * N
    a = tl.load(X1 + idx, mask=mask & (idx < N), other=0.0)
    b = tl.load(X2 + (idx - N), mask=mask & (idx >= N), other=0.0)
    tl.store(OUT + idx, tl.where(idx < N, a, b), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        x1 = x1.reshape(-1)
        x2 = x2.reshape(-1)
        n = x1.numel()
        equal_out = torch.empty((), dtype=torch.bool, device=x1.device)
        cat_out = torch.empty(2 * n, dtype=x1.dtype, device=x1.device)
        BLOCK = 256
        grid = ((2 * n + BLOCK - 1) // BLOCK,)
        _equal_kernel[grid](x1, x2, equal_out, n, BLOCK=BLOCK)
        _cat_kernel[grid](x1, x2, cat_out, n, BLOCK=BLOCK)
        return equal_out, cat_out
