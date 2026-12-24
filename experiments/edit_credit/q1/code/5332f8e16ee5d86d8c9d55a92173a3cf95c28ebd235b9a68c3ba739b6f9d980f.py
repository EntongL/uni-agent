import torch
import triton
import triton.language as tl


@triton.jit
def _cat_kernel(X1, X2, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(X1 + offs, mask=mask)
    b = tl.load(X2 + offs, mask=mask)
    tl.store(Out + offs, a, mask=mask)
    tl.store(Out + N + offs, b, mask=mask)


@triton.jit
def _equal_kernel(X1, X2, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(X1 + offs, mask=mask, other=0.0)
    b = tl.load(X2 + offs, mask=mask, other=0.0)
    tl.store(Out, tl.min(tl.sum((a != b).to(tl.int32), axis=0)) == 0)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        n = x1.numel()
        dev = x1.device
        cat_result = torch.empty((2 * n,), dtype=x1.dtype, device=dev)
        equal_result = torch.empty((), dtype=torch.bool, device=dev)
        _cat_kernel[(1,)](x1, x2, cat_result, n, BLOCK=n)
        _equal_kernel[(1,)](x1, x2, equal_result, n, BLOCK=n)
        return equal_result, cat_result
