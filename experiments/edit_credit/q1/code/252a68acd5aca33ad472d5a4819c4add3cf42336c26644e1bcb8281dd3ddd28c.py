import torch
import triton
import triton.language as tl


@triton.jit
def _equal_kernel(X1, X2, OUT, N, BLOCK: tl.constexpr):
    # Single program reduces the whole tensor to one bool: all elements equal.
    result = tl.full((1,), 1, tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        a = tl.load(X1 + offs, mask=mask, other=0.0)
        b = tl.load(X2 + offs, mask=mask, other=0.0)
        eq = tl.where(mask, (a == b).to(tl.int32), 1)
        result = result * tl.min(eq, 0)
    tl.store(OUT, tl.min(result, 0).to(OUT.dtype.element_ty))


@triton.jit
def _cat_kernel(X1, X2, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < 2 * N
    first = offs < N
    a = tl.load(X1 + offs, mask=first, other=0.0)
    b = tl.load(X2 + (offs - N), mask=(~first) & (offs < 2 * N), other=0.0)
    tl.store(OUT + offs, tl.where(first, a, b), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        n = x1.numel()
        equal_result = torch.empty((), dtype=torch.bool, device=x1.device)
        cat_result = torch.empty(2 * n, dtype=x1.dtype, device=x1.device)

        BLOCK = 256
        _equal_kernel[(1,)](x1, x2, equal_result, n, BLOCK=BLOCK)
        _cat_kernel[(triton.cdiv(2 * n, BLOCK),)](x1, x2, cat_result, n, BLOCK=BLOCK)

        return equal_result, cat_result
