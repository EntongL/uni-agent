import torch
import triton
import triton.language as tl


@triton.jit
def _fused_equal_cat_kernel(X1, X2, CAT_OUT, EQUAL_OUT, N, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK
    idx = off + tl.arange(0, BLOCK)
    cat_mask = idx < 2 * N
    a = tl.load(X1 + idx, mask=cat_mask & (idx < N), other=0.0)
    b = tl.load(X2 + (idx - N), mask=cat_mask & (idx >= N), other=0.0)
    tl.store(CAT_OUT + idx, tl.where(idx < N, a, b), mask=cat_mask)
    eq_mask = idx < N
    x1 = tl.load(X1 + idx, mask=eq_mask, other=0.0)
    x2 = tl.load(X2 + idx, mask=eq_mask, other=0.0)
    diff = tl.abs(x1 - x2)
    tl.store(EQUAL_OUT, tl.max(diff, axis=0) < 1e-6)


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
        _fused_equal_cat_kernel[grid](x1, x2, cat_out, equal_out, n, BLOCK=BLOCK)
        return equal_out, cat_out
