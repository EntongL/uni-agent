import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_cos_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_size = tl.num_programs(0)
    start = pid * BLOCK_SIZE
    for off in tl.range(start, N, BLOCK_SIZE * block_size):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        y = tl.cos(tl.log(1.0 + x))
        tl.store(Y + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _log1p_cos_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
