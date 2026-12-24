import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_reshape_kernel(X, Y, B, H, W, ROWS_PER_PROG: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    wmask = offs < W
    base_row = pid * ROWS_PER_PROG
    for i in range(ROWS_PER_PROG):
        r = base_row + i
        b = r // (H * W)
        rem = r % (H * W)
        h = rem // W
        w = rem % W
        xbase = X + (b * H + h) * W
        vals = tl.load(xbase + offs, mask=wmask)
        keep = (w >= offs) & wmask
        vals = tl.where(keep, vals, 0.0)
        tl.store(Y + r * BLOCK_SIZE + offs, vals, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        y = torch.empty((B, H * W), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(W)
        total = B * H * W
        ROWS_PER_PROG = triton.cdiv(total, 256)
        _triu_reshape_kernel[(256,)](x, y, B, H, W, ROWS_PER_PROG=ROWS_PER_PROG, BLOCK_SIZE=BLOCK_SIZE)
        return y
