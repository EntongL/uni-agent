import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(X, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0)
    acc = tl.cumsum(x) - 1
    tl.store(Out + offs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        _cumsum_sub_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
