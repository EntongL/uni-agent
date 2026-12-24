import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Y, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0)
    lx = tl.log(x)
    cs = tl.cumsum(lx, 0)
    tl.store(Y + offs, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        y = torch.empty_like(x)
        bs = triton.next_power_of_2(n)
        _log_cumsum_kernel[(1,)](x, y, n, BLOCK_SIZE=bs)
        return y
