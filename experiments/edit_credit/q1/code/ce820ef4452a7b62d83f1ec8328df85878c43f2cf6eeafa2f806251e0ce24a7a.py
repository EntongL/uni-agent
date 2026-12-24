import torch
import triton
import triton.language as tl


@triton.jit
def _equal_cat_kernel(X1, X2, Scratch, Cat, N, BLOCK: tl.constexpr):
    # Single kernel producing both outputs.
    # Cat has length 2*N: first N elements from X1, next N from X2.
    offs = tl.arange(0, BLOCK)
    mask = offs < (2 * N)
    in_first = offs < N
    src1 = tl.load(X1 + offs, mask=in_first & mask, other=0.0)
    src2 = tl.load(X2 + (offs - N), mask=(~in_first) & mask, other=0.0)
    val = tl.where(in_first, src1, src2)
    tl.store(Cat + offs, val, mask=mask)
    # Equality over the N elements of X1/X2.
    a = tl.load(X1 + offs, mask=in_first, other=0.0)
    b = tl.load(X2 + offs, mask=in_first, other=0.0)
    eq = tl.sum(tl.where(a == b, 1, 0).to(tl.int32), axis=0)
    tl.atomic_min(Scratch, tl.where(eq == N, 1, 0))


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        n = x1.numel()
        scratch = torch.ones((), dtype=torch.int32, device=x1.device)
        cat_result = torch.empty(2 * n, dtype=x1.dtype, device=x1.device)
        BLOCK = 256
        grid = (triton.cdiv(2 * n, BLOCK),)
        _equal_cat_kernel[grid](x1, x2, scratch, cat_result, n, BLOCK=BLOCK)
        equal_result = scratch.to(torch.bool)
        return equal_result, cat_result
