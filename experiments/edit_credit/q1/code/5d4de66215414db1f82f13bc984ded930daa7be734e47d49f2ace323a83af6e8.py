import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, OUT, N, scalar, BLOCK_SIZE: tl.constexpr):
    # One program handles the whole (small) tensor: load every element,
    # add the scalar, sort ascending, store the sorted 1-D result.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float('inf'))
    x = x + scalar
    x = tl.sort(x, dim=0)
    tl.store(OUT + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        _add_sort_kernel[(1,)](x, out, N, self.scalar, BLOCK_SIZE=BLOCK_SIZE)
        return out
