import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    lx = tl.log(x)
    cs = tl.cumsum(lx, axis=0)
    tl.store(out_ptr + offs, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(max(1, n))
        _log_cumsum_kernel[(1,)](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
