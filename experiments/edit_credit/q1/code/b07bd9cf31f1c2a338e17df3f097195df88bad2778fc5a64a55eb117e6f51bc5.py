import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(X + offs, mask=mask, other=0.0)
    logv = tl.log(vals)
    csum = tl.cumsum(logv)
    tl.store(Y + offs, csum, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        _log_cumsum_kernel[(1,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
