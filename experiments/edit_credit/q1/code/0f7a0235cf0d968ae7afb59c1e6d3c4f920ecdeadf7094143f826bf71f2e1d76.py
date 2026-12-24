import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_reshape_kernel(X, Y, B, H, W, ROWS_PER_ITER, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = B * H * W
    offs = tl.arange(0, BLOCK_SIZE)
    wmask = offs < W
    for r in tl.range(pid, total, nprog):
        b = r // (H * W)
        rem = r % (H * W)
        h = rem // W
        w = rem % W
        base = X + (b * H + h) * W
        vals = tl.load(base + offs, mask=wmask)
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
        ROWS_PER_ITER = max(1, total // 256)
        _triu_reshape_kernel[(256,)](x, y, B, H, W, ROWS_PER_ITER, BLOCK_SIZE=BLOCK_SIZE)
        return y
