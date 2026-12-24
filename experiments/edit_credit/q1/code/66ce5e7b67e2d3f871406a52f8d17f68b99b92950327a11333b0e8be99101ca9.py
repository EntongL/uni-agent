import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1_1d(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # single 1D cumulative sum along the flattened vector, then subtract 1
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    csum = tl.cumsum(x, axis=0)
    tl.store(y_ptr + offs, csum - 1.0, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(n)
        _cumsum_sub1_1d[(1,)](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
