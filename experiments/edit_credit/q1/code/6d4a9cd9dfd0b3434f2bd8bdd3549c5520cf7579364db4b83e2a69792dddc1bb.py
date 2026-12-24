import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1_kernel(X, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0)
    acc = tl.cumsum(x)
    tl.store(Out + offs, acc - 1, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 256
        while block < n:
            block *= 2
        _cumsum_sub1_kernel[(1,)](x, out, n, BLOCK=block)
        return out
