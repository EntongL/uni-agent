import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Y, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0)
    lx = tl.log(x)
    in_block = tl.cumsum(lx, 0)
    if pid > 0:
        # exclusive scan of all prior block partials
        po = tl.arange(0, BLOCK_SIZE)
        pv = tl.load(X + po, mask=po < pid, other=0.0, volatile=True)
        base = tl.cumsum(pv, 0)[pid]
        out = in_block + base
    else:
        out = in_block
    tl.store(Y + offs, out, mask=mask)
    # write this block's partial sum for later blocks to read
    tl.store(X + pid, tl.sum(lx, 0))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        y = torch.empty_like(x)
        if n <= 1024:
            bs = triton.next_power_of_2(n)
            grid = (1,)
        else:
            bs = 1024
            grid = (triton.cdiv(n, 1024),)
        _log_cumsum_kernel[grid](x, y, n, BLOCK_SIZE=bs)
        return y
