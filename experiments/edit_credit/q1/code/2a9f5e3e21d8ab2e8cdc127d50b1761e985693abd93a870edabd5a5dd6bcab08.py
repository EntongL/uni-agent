import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, OUT, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < X.shape[0]
    x = tl.load(X + offs, mask=mask)
    lx = tl.log(x)
    cs = tl.cumsum(lx, axis=0)
    tl.store(OUT + offs, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(max(1, n))
        _log_cumsum_kernel[(1,)](x, out, BLOCK_SIZE=BLOCK_SIZE)
        return out
