import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    lx = tl.log(x)
    # inclusive prefix sum along the (single) dim 0 axis
    out = tl.cumsum(lx, 0)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)

        # choose a block that covers the whole (small) 1-D tensor
        BLOCK_SIZE = triton.next_power_of_2(N)
        if BLOCK_SIZE < 16:
            BLOCK_SIZE = 16
        grid = (triton.cdiv(N, BLOCK_SIZE),)

        _log_cumsum_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
