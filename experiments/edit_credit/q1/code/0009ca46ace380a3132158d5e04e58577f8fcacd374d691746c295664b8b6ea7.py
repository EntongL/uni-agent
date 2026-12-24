import torch
import triton
import triton.language as tl


@triton.jit
def _equal_kernel(X1, X2, Out, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(X1 + offs, mask=mask, other=0.0)
    b = tl.load(X2 + offs, mask=mask, other=0.0)
    diff = tl.where(mask, a - b, 0.0)
    tl.store(Out, tl.min(tl.abs(diff), axis=0) == 0)


@triton.jit
def _cat_kernel(X1, X2, Out, N, BLOCK: tl.constexpr):
    # cat along dim 0: out[:N] = x1, out[N:] = x2
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    first = offs < N
    second = (offs >= N) & (offs < 2 * N)
    a = tl.load(X1 + (offs - N), mask=second, other=0.0)
    b = tl.load(X2 + offs, mask=first, other=0.0)
    tl.store(Out + offs, tl.where(first, b, a), mask=(first | second))


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        n = x1.numel()
        dev = x1.device
        equal_result = torch.empty((), dtype=torch.bool, device=dev)
        cat_result = torch.empty((x1.shape[0] + x2.shape[0],), dtype=x1.dtype, device=dev)
        BLOCK = 256
        _equal_kernel[(1,)](x1, x2, equal_result, n, BLOCK=BLOCK)
        _cat_kernel[(2,)](x1, x2, cat_result, n, BLOCK=BLOCK)
        return equal_result, cat_result
