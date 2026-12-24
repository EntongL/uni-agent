import torch
import triton
import triton.language as tl


@triton.jit
def _floor_global_max(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    running = float("-inf")
    for start in tl.range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        xf = tl.floor(x)
        xf = tl.where(mask, xf, float("-inf"))
        running = tl.maximum(running, tl.max(xf, 0))
    tl.store(OUT, running)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xc = x.contiguous()
        N = xc.numel()
        out = torch.empty((), device=x.device, dtype=xc.dtype)
        _floor_global_max[(1,)](xc, out, N, BLOCK_SIZE=1024)
        return out
