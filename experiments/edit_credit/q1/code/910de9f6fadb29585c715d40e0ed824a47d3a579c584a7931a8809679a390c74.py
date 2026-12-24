import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # One program per row (1-D cumsum along the flattened row of length N).
    row = tl.program_id(0)
    xbase = X + row * N
    ybase = Y + row * N
    total = 0.0
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(xbase + offs, mask=mask, other=0.0)
        c = tl.cumsum(x)
        c = c + total
        tl.store(ybase + offs, c - 1.0, mask=mask)
        total = total + tl.sum(x)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        dim = self.dim % x.dim()
        x2 = x.contiguous().view(-1, orig_shape[dim])
        n = orig_shape[dim]
        rows = x2.shape[0]
        y = torch.empty_like(x2, dtype=self.dtype)
        BLOCK_SIZE = max(16, triton.next_power_of_2(n))
        _cumsum_sub_kernel[(rows,)](x2, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y.view(orig_shape)
