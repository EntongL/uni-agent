import torch
import triton
import triton.language as tl


@triton.jit
def _equal_kernel(X1, X2, OUT, N, BLOCK: tl.constexpr):
    # Single program: out = 1 if every element of x1 equals the corresponding
    # element of x2, else 0.  Reduction stays entirely inside the kernel.
    acc = 1
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        a = tl.load(X1 + offs, mask=mask, other=0.0)
        b = tl.load(X2 + offs, mask=mask, other=0.0)
        eq = (a == b).to(tl.int32)
        acc = tl.minimum(acc, tl.min(eq, 0))
    tl.store(OUT, acc)


@triton.jit
def _cat_kernel(X1, X2, OUT, N, BLOCK: tl.constexpr):
    # out = concat(x1, x2) along the (flattened) dim
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    first = tl.load(X1 + offs, mask=mask, other=0.0)
    second = tl.load(X2 + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, first, mask=mask)
    tl.store(OUT + N + offs, second, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        n = x1.numel()
        equal_result = torch.empty((), dtype=torch.int32, device=x1.device)
        cat_result = torch.empty((n * 2,), dtype=x1.dtype, device=x1.device)
        BLOCK = 256
        _equal_kernel[(1,)](x1, x2, equal_result, n, BLOCK=BLOCK)
        _cat_kernel[(triton.cdiv(n, BLOCK),)](x1, x2, cat_result, n, BLOCK=BLOCK)
        return equal_result != 0, cat_result
